import csv
import io
import json
import shutil
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from typing import Any, Callable, ContextManager
from pathlib import Path
from threading import Barrier
from unittest.mock import Mock, patch

import httpx
from openai import OpenAI

import evaluate_ists as evaluator
from ists_converter import json_to_wa, parse_wa


def completion(text: str) -> httpx.Response:
    body = {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}
    return httpx.Response(200, json=body)


def proxy(handler: Callable[[httpx.Request], httpx.Response]) -> ContextManager[Mock]:
    def client(**settings: Any) -> OpenAI:
        return OpenAI(http_client=httpx.Client(transport=httpx.MockTransport(handler)), **settings)

    return patch.object(evaluator, "OpenAI", side_effect=client)


class EvaluationTests(unittest.TestCase):
    def test_progress_callbacks_count_cached_and_new_replies(self) -> None:
        """Report usage only for new replies and rescore saved domains on resume."""
        body = {"choices": [{"message": {"role": "assistant", "content": '{"alignments":[]}'},
                             "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}}
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            args = evaluator.arguments([
                "--model", "local", "--prompt", "prompts/training/system/sft.json.txt",
                "--domain", "images", "--limit", "2", "--workers", "2", "--run-dir", tmp,
            ])
            progress = Mock()
            results = Mock()
            transport = Mock(side_effect=lambda request: httpx.Response(200, json=body))
            with proxy(transport):
                evaluator.run(args, on_progress=progress, on_result=results)
            self.assertEqual(transport.call_count, 2)
            self.assertEqual([call.args[:2] for call in progress.call_args_list], [(0, 2), (1, 2), (2, 2)])
            self.assertIsNone(progress.call_args_list[0].args[2])
            self.assertEqual(progress.call_args.args[2]["completion_tokens"], 5)
            self.assertEqual(results.call_args.args[1]["pairs"], 2)
            progress.reset_mock()
            results.reset_mock()
            with proxy(Mock(side_effect=AssertionError("unexpected API call"))):
                evaluator.run(args, on_progress=progress, on_result=results)
            progress.assert_called_once_with(2, 2, None)
            self.assertEqual(results.call_args.args[1]["pairs"], 2)

    def test_sft_benchmark_uses_training_inputs(self) -> None:
        """Check the actual chat request in both chunk modes, including the system prompt."""
        from training.prepare_data import Example, instructions_for

        for mode in evaluator.CHUNK_MODES:
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                args = evaluator.arguments([
                    "--model", "local", "--prompt", f"prompts/training/{mode}/sft.json.txt",
                    "--domain", "images", "--limit", "1", "--run-dir", tmp,
                ])
                transport = Mock(return_value=completion('{"alignments":[]}'))
                with proxy(transport), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    evaluator.run(args)
                messages = json.loads(transport.call_args.args[0].content)["messages"]
                pair = evaluator.load_pairs("images", mode, 1)[0].indexed(mode)
                expected = Example("images", pair, "").conversation(instructions_for(mode))
                self.assertEqual(messages, expected["prompt"])
                self.assertIn("1:", messages[1]["content"])

    def test_corrected_few_shot_prompt_replaces_placeholder(self) -> None:
        path = evaluator.ROOT / "prompts/corrected/system/one-shot.ists.txt"
        prompt = evaluator.Prompt.from_path(path, None)
        example: evaluator.TrainingRecord = {
            "id": 17,
            "raw": ("A sample sentence", "Another sample"),
            "inputs": ("A sample sentence", "Another sample"),
            "gold": json_to_wa(evaluator.SentenceContext.from_raw(17, "A sample sentence", "Another sample"),
                              {"alignments": []}),
        }
        with patch.object(evaluator, "select_few_shot_examples", return_value=[example]) as select:
            rendered, example_ids = evaluator.prompt_for_domain(prompt, "headlines", 123)

        select.assert_called_once_with("headlines", "system", 1, 123)
        self.assertEqual(example_ids, [17])
        self.assertNotIn("{{FEW_SHOT_EXAMPLES}}", rendered.text)
        self.assertIn("Example 1\nSentence 1: A sample sentence", rendered.text)
        self.assertIn('Sentence 2: Another sample\nCorrect answer:\n<sentence id="17"', rendered.text)

    def test_few_shot_selection_is_repeatable_and_excludes_test_pairs(self) -> None:
        test_pair = evaluator.Pair(1, ("Sentence One", "Sentence Two"), ("Sentence One", "Sentence Two"), "")
        training: list[evaluator.TrainingRecord] = []
        for i, raw in enumerate([
            ("Sentence Two", "Sentence One"),  # Reversed test pair.
            ("A clean pair", "Another clean pair"),
            ("A second pair", "Its counterpart"),
        ], start=10):
            context = evaluator.SentenceContext.from_raw(i, *raw)
            gold = json_to_wa(context, {"alignments": []})
            training.append({"id": i, "raw": raw, "inputs": raw, "gold": gold})
        with patch.object(evaluator, "load_pairs", return_value=[test_pair]) as load_test, \
                patch.object(evaluator, "load_training_examples", return_value=training):
            first = evaluator.select_few_shot_examples("headlines", "system", 2, 42)
            second = evaluator.select_few_shot_examples("headlines", "system", 2, 42)

        load_test.assert_called_with("headlines", "system", None)
        self.assertEqual([item["id"] for item in first], [item["id"] for item in second])
        self.assertEqual({item["id"] for item in first}, {11, 12})

    def test_few_shot_examples_use_clean_ists_and_canonical_json(self) -> None:
        example: evaluator.TrainingRecord = {
            "id": 1,
            "raw": ("first unaligned", "second unaligned"),
            "inputs": ("first unaligned", "second unaligned"),
            "gold": '''<sentence id="1" status="">
// first unaligned
// second unaligned
<source>
1 first :
2 unaligned :
</source>
<translation>
1 second :
2 unaligned :
</translation>
<alignment>
1 <==> 1 // EQUI // 5 // first <==> second
2 <==> 0 // NOALI // 0 // unaligned <==> -not aligned-
0 <==> 2 // NOALI // 0 // -not aligned- <==> unaligned
</alignment>
</sentence>''',
        }

        iSTS = evaluator.format_few_shot_examples([example], "ists")
        self.assertIn("Example 1\nSentence 1: first unaligned", iSTS)
        self.assertIn("Correct answer:\n<sentence id=\"1\"", iSTS)
        self.assertNotIn("// first unaligned", iSTS)
        self.assertIn("2 <==> 0 // NOALI // NIL", iSTS)
        self.assertIn("0 <==> 2 // NOALI // NIL", iSTS)

        json_example = evaluator.format_few_shot_examples([example], "json")
        answer = json.loads(json_example.split("Correct answer:\n", 1)[1])
        self.assertEqual(answer["alignments"][1], {
            "source_indices": [2], "target_indices": [], "label": "NOALI", "score": 0,
        })
        self.assertEqual(answer["alignments"][2], {
            "source_indices": [], "target_indices": [2], "label": "NOALI", "score": 0,
        })
        self.assertNotIn("// NIL //", iSTS)
        self.assertNotIn("// 5 //", iSTS)

    def test_corrected_examples_match_in_both_formats(self) -> None:
        """Check the real seed-42 samples against the score rubric and held-out pairs."""
        test = {evaluator.normalize_sentence_pair(*pair.raw) for domain in evaluator.DOMAINS
                for pair in evaluator.load_pairs(domain, "system", None)}
        for domain in evaluator.DOMAINS:
            examples = evaluator.select_few_shot_examples(domain, "system", 8, 42)
            keys = {evaluator.normalize_sentence_pair(*e["raw"]) for e in examples}
            self.assertEqual(len(keys), 8)
            self.assertTrue(keys.isdisjoint(test))
            if domain == "images":
                self.assertNotIn(673, [e["id"] for e in examples])
            for example in examples:
                reference, = parse_wa(example["gold"])
                self.assertIsNone(evaluator.score_conflict(reference))
                for fmt in ("json", "ists"):
                    text = evaluator.format_few_shot_examples([example], fmt).split("Correct answer:\n")[1]
                    pair = evaluator.Pair(**example)
                    decoded, = parse_wa(evaluator.prediction(pair, text, fmt))
                    self.assertEqual(decoded.alignments, reference.alignments)

    def test_prepare_and_resume_with_reasoning_effort(self) -> None:
        """Prepare locally, then guard cached replies against prompt and reasoning changes."""
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            argv = ["--model", "alias", "--prompt", "prompts/corrected/system/one-shot.json.txt",
                    "--domain", "images", "--limit", "1", "--run-dir", tmp, "--reasoning-effort", "low"]
            with patch.object(evaluator, "OpenAI", side_effect=AssertionError("unexpected client")):
                run = evaluator.run(evaluator.arguments([*argv, "--prepare-only"]))
            folder = run / "images"
            self.assertFalse((folder / "raw").exists())
            prompt = (folder / "prompt.txt").read_text()
            config = json.loads((run / "run.json").read_text())
            self.assertEqual(config["rendered_prompt_sha256"]["images"], evaluator.digest(prompt.encode()))
            self.assertEqual(config["sampling"], {"reasoning_effort": "low"})
            payload = completion('{"alignments":[]}').json()
            payload["usage"] = {"completion_tokens_details": {"reasoning_tokens": 9}}
            transport = Mock(return_value=httpx.Response(200, json=payload))
            with proxy(transport):
                evaluator.run(evaluator.arguments(argv))
                sent = json.loads(transport.call_args.args[0].content)
                self.assertEqual(sent["reasoning_effort"], "low")
                self.assertEqual(sent["messages"][0]["content"], prompt.strip())
                with self.assertRaisesRegex(ValueError, "Run settings"):
                    evaluator.run(evaluator.arguments([*argv[:-1], "medium"]))
                with patch.object(evaluator, "format_few_shot_examples", return_value="new text"):
                    with self.assertRaisesRegex(ValueError, "Run settings"):
                        evaluator.run(evaluator.arguments(argv))
                self.assertEqual(transport.call_count, 1)
            self.assertEqual(json.loads((folder / "replies.jsonl").read_text())["reasoning_tokens"], 9)
            self.assertEqual((folder / "prompt.txt").read_text(), prompt)
            with (run / "results.csv").open() as file:
                row = next(csv.DictReader(file))
                self.assertEqual(row["reasoning_effort"], "low")
                self.assertEqual(row["reasoning_tokens_positive"], "1")

    def test_vllm_thinking_and_missing_usage(self) -> None:
        """Send a template option without inferring a reasoning budget from unavailable usage."""
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            argv = ["--model", "local", "--prompt", "prompts/corrected/system/zero-shot.json.txt",
                    "--limit", "1", "--run-dir", tmp, "--thinking", "off"]
            transport = Mock(return_value=completion('{"alignments":[]}'))
            with proxy(transport):
                run = evaluator.run(evaluator.arguments(argv))
            request = json.loads(transport.call_args.args[0].content)
            self.assertEqual(request["chat_template_kwargs"], {"enable_thinking": False})
            self.assertNotIn("reasoning_effort", request)
            with (run / "results.csv").open() as file:
                row = next(csv.DictReader(file))
            self.assertEqual(row["thinking"], "off")
            self.assertEqual(row["reasoning_tokens_reported"], "0")
            self.assertEqual(row["reasoning_tokens_positive"], "")
            with self.assertRaises(SystemExit):
                evaluator.arguments([*argv, "--reasoning-effort", "low"])

    def test_reference_round_trip(self) -> None:
        # Includes an empty gold alignment, noncontiguous spans, M:N and EQUI_POL.
        for domain in evaluator.DOMAINS:
            with self.subTest(domain=domain), tempfile.TemporaryDirectory() as tmp:
                pairs = evaluator.load_pairs(domain, "system", None)
                wa = Path(tmp) / "system.wa"
                wa.write_text("\n".join(evaluator.prediction(p, p.gold, "ists") for p in pairs))
                scores = evaluator.score(pairs, wa)
                self.assertEqual([v for k, v in scores.items() if k.startswith("f1_")], ["1.0000"] * 5)

    def test_chat_request_resume_and_repair(self) -> None:
        pairs = evaluator.load_pairs("answers-students", "golden", 2)
        with tempfile.TemporaryDirectory(prefix="iSTS run ") as tmp, redirect_stdout(io.StringIO()):
            args = evaluator.arguments([
                "--model", "proxy-alias", "--base-url", "http://localhost:4000/v1",
                "--prompt", "prompts/golden/one-shot.ists.txt", "--limit", "2", "--run-dir", tmp,
            ])
            refused = httpx.Response(401, json={"error": {"message": "bad key"}})
            transport = Mock(side_effect=[completion(pairs[0].gold), refused])
            with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key"}), proxy(transport):
                with self.assertRaisesRegex(RuntimeError, "answers-students pair 2"):
                    evaluator.run(args)
                request = transport.call_args_list[0].args[0]
                self.assertEqual(str(request.url), "http://localhost:4000/v1/chat/completions")
                self.assertEqual(request.headers["Authorization"], "Bearer test-key")
                sent = json.loads(request.content)
                self.assertEqual(sent["model"], "proxy-alias")
                prompt = (evaluator.ROOT / "prompts/golden/one-shot.ists.txt").read_text().strip()
                self.assertEqual(sent["messages"], [
                    {"role": "system", "content": prompt}, {"role": "user", "content": pairs[0].message()},
                ])
                self.assertIn("[ both ]", sent["messages"][1]["content"])

            transport = Mock(return_value=completion("malformed"))
            with patch.dict("os.environ", {"OPENAI_API_KEY": ""}), proxy(transport):
                directory = evaluator.run(args)
                self.assertEqual(transport.call_count, 1)
                self.assertNotIn("Authorization", transport.call_args.args[0].headers)
            domain = directory / "answers-students"
            self.assertIn("2", json.loads((domain / "review.json").read_text()))
            with (directory / "results.csv").open() as f:
                row = next(csv.DictReader(f))
                self.assertEqual((row["pairs"], row["invalid"]), ("2", "1"))
                self.assertEqual(row["json_conversion_failed"], "")
                self.assertLess(float(row["f1_ali"]), 1.0)
            (domain / "repairs/2.txt").write_text(pairs[1].gold)
            manifest = directory / "run.json"
            config = json.loads(manifest.read_text())
            config["scorer_sha256"]["penalty"] = "previous-script-hash"
            manifest.write_text(json.dumps(config))
            with proxy(Mock(side_effect=AssertionError("unexpected API call"))):
                evaluator.run(args)
            replies = [json.loads(line) for line in (domain / "replies.jsonl").read_text().splitlines()]
            self.assertEqual([r["id"] for r in replies], [1, 2])
            self.assertEqual(replies[1]["content"], "malformed")
            self.assertEqual(replies[1]["repair"], pairs[1].gold)
            self.assertIsNone(replies[1]["error"])
            self.assertEqual(len(parse_wa((domain / "gold.wa").read_text())), 2)
            self.assertEqual(
                json.loads(manifest.read_text())["scorer_sha256"]["penalty"],
                evaluator.digest(evaluator.PENALTY.read_bytes()),
            )
            self.assertEqual(json.loads((domain / "raw/2.json").read_text())["choices"][0]["message"]["content"],
                             "malformed")
            with (directory / "results.csv").open() as f:
                row = next(csv.DictReader(f))
                self.assertEqual((row["invalid"], row["repaired"], row["f1_type_score_penalty"]),
                                 ("0", "1", "1.0000"))

    def test_json_token_indices_and_modifiers(self) -> None:
        pair = evaluator.load_pairs("answers-students", "system", 1)[0]
        self.assertNotIn("[", pair.message())
        answer = {"alignments": [
            {"source_ids": [2, 3, 4, 5], "translation_ids": [1, 2, 3, 4], "label": "EQUI_FACT_POL", "score": 5},
            {"source_ids": [], "translation_ids": [6], "label": "NOALI", "score": None},
        ]}
        wa = evaluator.prediction(pair, json.dumps(answer), "jacyna-json")
        self.assertIn("2 3 4 5 <==> 1 2 3 4 // EQUI_FACT_POL // 5", wa)
        self.assertIn("0 <==> 6 // NOALI // NIL", wa)
        answer["alignments"][0]["source_ids"] = [999]
        with self.assertRaisesRegex(ValueError, "outside"):
            evaluator.prediction(pair, json.dumps(answer), "jacyna-json")

    def test_json_conversion_counts_and_repairs(self) -> None:
        prediction = {"alignments": [
            {"source_indices": [2, 3, 4, 5], "target_indices": [1, 2, 3, 4], "label": "EQUI", "score": 5},
        ]}
        valid = json.dumps(prediction)
        bad_syntax = '  {"alignments": [\n'
        bad_schema = '{"alignments": [{}]}'
        replies = [completion(valid), completion(bad_syntax), completion(bad_schema)]
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()) as stdout:
            args = evaluator.arguments([
                "--model", "proxy-alias", "--prompt", "prompts/system/zero-shot.json.txt",
                "--limit", "3", "--run-dir", directory,
            ])
            transport = Mock(side_effect=replies)
            with proxy(transport):
                run_dir = evaluator.run(args)
            self.assertEqual(transport.call_count, 3)
            self.assertIn("JSON conversion failures: 2/3 (1 with invalid JSON syntax)", stdout.getvalue())
            with (run_dir / "results.csv").open() as f:
                result = next(csv.DictReader(f))
            self.assertEqual((result["json_conversion_failed"], result["malformed_json"]), ("2", "1"))
            domain = run_dir / "answers-students"
            malformed = domain / "malformed"
            self.assertIn(f"Failed replies: {malformed}", stdout.getvalue())
            self.assertEqual(
                {path.name: path.read_text() for path in malformed.iterdir()},
                {"2.txt": bad_syntax, "3.txt": bad_schema},
            )
            annotations = parse_wa((domain / "predictions.wa").read_text())
            self.assertEqual(annotations[0].prediction_dict(), prediction)
            self.assertEqual([item.alignments for item in annotations[1:]], [(), ()])

            repair = domain / "repairs/2.txt"
            shutil.copyfile(malformed / "2.txt", repair)
            repair.write_text(valid)
            with proxy(Mock(side_effect=AssertionError("unexpected API call"))):
                evaluator.run(args)
            with (run_dir / "results.csv").open() as f:
                result = next(csv.DictReader(f))
            self.assertEqual((result["json_conversion_failed"], result["malformed_json"], result["repaired"]),
                             ("1", "0", "1"))
            self.assertEqual((malformed / "2.txt").read_text(), bad_syntax)
            self.assertEqual(set(json.loads((domain / "review.json").read_text())), {"3"})

    def test_canonical_json_prompts_use_the_canonical_schema(self) -> None:
        legacy_reply = json.dumps({"alignments": [
            {"source_ids": [1], "translation_ids": [1, 2, 3, 4], "label": "EQUI", "score": 5},
        ]})
        for chunks in ("system", "golden"):
            pair = evaluator.load_pairs("answers-students", chunks, 1)[0]
            payload = parse_wa(pair.gold)[0].prediction_dict()
            for shots, prompt_name in ((0, "zero-shot"), (1, "one-shot")):
                with self.subTest(chunks=chunks, shots=shots), tempfile.TemporaryDirectory() as directory:
                    prompt = evaluator.ROOT / "prompts" / chunks / f"{prompt_name}.json.txt"
                    args = evaluator.arguments([
                        "--model", "proxy-alias", "--prompt", str(prompt), "--limit", "1", "--run-dir", directory,
                    ])
                    response = legacy_reply if shots == 0 else json.dumps(payload)
                    transport = Mock(return_value=completion(response))
                    with proxy(transport), redirect_stdout(io.StringIO()):
                        run_dir = evaluator.run(args)
                    request = json.loads(transport.call_args.args[0].content)
                    self.assertEqual(request["messages"][0]["content"], prompt.read_text().strip())
                    self.assertEqual(request["messages"][1]["content"], pair.message())
                    with (run_dir / "results.csv").open() as f:
                        row = next(csv.DictReader(f))
                    self.assertEqual(row["format"], "json")
                    self.assertEqual(row["json_conversion_failed"], "1" if shots == 0 else "0")
                    if shots == 1:
                        self.assertEqual(row["f1_type_score_no_penalty"], "1.0000")

    def test_renamed_json_formats_resume_with_saved_replies(self) -> None:
        reply = completion('{"alignments": []}')
        for old_format, new_format in (("canonical-json", "json"), ("json", "jacyna-json")):
            with self.subTest(format=new_format), tempfile.TemporaryDirectory() as directory:
                args = evaluator.arguments([
                    "--model", "proxy-alias", "--prompt", f"prompts/system/zero-shot.{new_format}.txt",
                    "--limit", "1", "--run-dir", directory,
                ])
                transport = Mock(return_value=reply)
                with proxy(transport), redirect_stdout(io.StringIO()):
                    run_dir = evaluator.run(args)
                request = json.loads(transport.call_args.args[0].content)
                expected = evaluator.ROOT / "prompts" / "system" / f"zero-shot.{new_format}.txt"
                self.assertEqual(request["messages"][0]["content"], expected.read_text().strip())

                manifest = run_dir / "run.json"
                config = json.loads(manifest.read_text())
                old_prompt = f"prompts/system/zero-shot.{old_format}.txt"
                manifest.write_text(json.dumps({**config, "format": old_format, "prompt": old_prompt}))
                with proxy(Mock(side_effect=AssertionError("unexpected API call"))), redirect_stdout(io.StringIO()):
                    evaluator.run(args)
                self.assertEqual(json.loads(manifest.read_text()), config)

    def test_prompt_directory_tracks_calls_and_resumes_a_partial_batch(self) -> None:
        """Count only missing calls across prompt directories and preserve cached results."""
        prompt_dir = evaluator.ROOT / "prompts/system"
        prompts = sorted(prompt_dir.glob("*.txt"))
        pair = evaluator.load_pairs("answers-students", "system", 1)[0]
        json_reply = json.dumps(parse_wa(pair.gold)[0].prediction_dict())
        replies = [pair.gold if p.name.endswith(".ists.txt") else json_reply for p in prompts]

        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            args = evaluator.arguments([
                "--model", "proxy-alias", "--prompt-dir", str(prompt_dir),
                "--domain", "answers-students", "--limit", "1", "--run-dir", directory,
            ])
            refused = httpx.Response(401, json={"error": {"message": "bad key"}})
            with proxy(Mock(side_effect=[completion(replies[0]), refused])), redirect_stderr(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "bad key"):
                    evaluator.run(args)
            self.assertTrue((Path(directory) / prompts[0].stem / "results.csv").is_file())

            transport = Mock(side_effect=[completion(reply) for reply in replies[1:]])
            with proxy(transport), redirect_stderr(io.StringIO()) as progress:
                output = evaluator.run(args)
            remaining = len(prompts) - 1
            self.assertEqual(transport.call_count, remaining)
            self.assertIn(f"{remaining}/{remaining}", progress.getvalue())
            self.assertIn(f"[{len(prompts)}/{len(prompts)}] {prompts[-1].name}", progress.getvalue())
            for call, prompt in zip(transport.call_args_list, prompts[1:]):
                request = json.loads(call.args[0].content)
                self.assertEqual(request["messages"][0]["content"], prompt.read_text().strip())
            for prompt in prompts:
                with (output / prompt.stem / "results.csv").open() as f:
                    self.assertEqual(next(csv.DictReader(f))["f1_type_score_no_penalty"], "1.0000")

    def test_parallel_requests_cache_successes_and_resume_in_pair_order(self) -> None:
        """Overlap requests, keep successful replies on error, and resume with a different pool size."""
        pairs = evaluator.load_pairs("answers-students", "system", 2)
        responses = {
            pairs[0].message(): completion(pairs[0].gold),
            pairs[1].message(): httpx.Response(401, json={"error": {"message": "bad key"}}),
        }
        barrier = Barrier(2, timeout=5)

        def proxy_reply(request: httpx.Request) -> httpx.Response:
            """Wait for both requests before returning either mocked response."""
            message = json.loads(request.content)["messages"][1]["content"]
            barrier.wait()
            return responses[message]

        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            argv = [
                "--model", "proxy-alias", "--prompt", "prompts/system/zero-shot.ists.txt",
                "--limit", "2", "--run-dir", directory,
            ]
            with proxy(proxy_reply), self.assertRaisesRegex(RuntimeError, "answers-students pair 2"):
                evaluator.run(evaluator.arguments([*argv, "--workers", "2"]))
            domain = Path(directory) / "answers-students"
            self.assertEqual([path.name for path in (domain / "raw").iterdir()], ["1.json"])

            transport = Mock(return_value=completion(pairs[1].gold))
            with proxy(transport):
                evaluator.run(evaluator.arguments([*argv, "--workers", "1"]))
            self.assertEqual(transport.call_count, 1)
            request = json.loads(transport.call_args.args[0].content)
            self.assertEqual(request["messages"][1]["content"], pairs[1].message())
            predictions = parse_wa((domain / "predictions.wa").read_text())
            self.assertEqual([annotation.context.sentence_id for annotation in predictions], ["1", "2"])

    def test_penalty_can_earn_credit_when_type_f1_is_zero(self) -> None:
        pair = evaluator.load_pairs("answers-students", "system", 1)[0]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.wa"
            payload = {"alignments": [
                {"source_indices": [7], "target_indices": [5], "label": "SIMI", "score": 4},
            ]}
            path.write_text(json_to_wa(pair.context(), payload) + "\n")
            metrics = evaluator.score([pair], path)
            self.assertEqual(metrics["f1_type_score_no_penalty"], "0.0000")
            self.assertGreater(float(metrics["f1_type_score_penalty"]), 0)
            path.write_text(json_to_wa(pair.context(), {"alignments": []}) + "\n")
            metrics = evaluator.score([pair], path)
            self.assertEqual(metrics["f1_type_score_penalty"], "0.0000")
