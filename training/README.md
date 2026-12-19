# Dotrenowanie iSTS

W katalogu głównym repozytorium przygotuj środowisko. Na węźle obliczeniowym
potrzebujesz Perla, GPU CUDA z BF16 i dostępu do wag. Na klastrze bez internetu
umieść wcześniej środowisko i model na dysku dostępnym z węzła.

```bash
uv sync --locked --group training --python 3.12
source .venv/bin/activate
```

## Jeden trening

```bash
python -m training.launch --model google/gemma-4-31B-it \
    --config training/configs/lora.yaml --hardware training/hardware/fsdp-4.yaml \
    --chunks system --smoke
```

`--smoke` wykonuje jeden krok bez akumulacji oraz krótką walidację. Przy pełnym
treningu FSDP2 pomija zapis wag. Usuń tę opcję, aby uruchomić cały eksperyment.
`--dry-run` wypisuje polecenie bez uruchamiania treningu ani wysyłania zadania.

- **Model** wybierasz przez `--model` z identyfikatorem Hugging Face albo ścieżką.
  Potrzebny jest model zgodny z `AutoModelForCausalLM` i tokenizer z szablonem
  obsługującym role system i user. Możesz wczytać własny plik Jinja przez
  `--chat-template`. Przy ewaluacji ustaw ten sam szablon na serwerze.
- **Metodę** wybierasz przez `--config`. LoRA i QLoRA domyślnie obejmują warstwy
  wykryte przez PEFT w trybie `all-linear`. Możesz podać np. `--target-modules q_proj,v_proj`,
  jeśli model ma takie projekcje. Parametry adaptera to ranga 16, alpha 32 i dropout 0,05.
- **Sprzęt** wybierasz przez `--hardware`. Profile w `training/hardware/` możesz
  kopiować i zmieniać niezależnie od modelu i metody.
- **Dane** wybierasz przez `--chunks system` lub `--chunks golden`.

| Metoda | Wagi | Learning rate | Epoki | Efektywny batch |
|---|---|---:|---:|---:|
| `lora.yaml` | zamrożone BF16 | 0.0001 | 3 | 16 |
| `qlora.yaml` | zamrożone NF4, obliczenia BF16 | 0.0001 | 3 | 16 |
| `full.yaml` | aktualizacja wag modelu | 0.00001 | 2 | 32 |

Opcje `--learning-rate`, `--rank`, `--epochs` i `--seed` zmieniają pojedynczy przebieg.

## Dobór liczby kart

W profilu `fsdp-4.yaml` jeden trening zajmuje cztery karty na jednym węźle.

```yaml
gpus: 4
strategy: fsdp
batch_size: 1
```

`single` używa jednej karty. W `ddp` każda karta mieści cały model i przetwarza
inną część partii. W `fsdp` FSDP2 dzieli wagi, gradienty i stany optymalizatora.
QLoRA w tej implementacji działa z `single` i `ddp`. LoRA oraz pełny trening
obsługują wszystkie trzy tryby.

Efektywny batch to liczba GPU × `batch_size` × liczba kroków akumulacji.
Przy LoRA i powyższym profilu skrypt wyliczy 4 kroki akumulacji.
Opcjonalne `effective_batch_size` w profilu nadpisuje wartość z konfiguracji
metody. Profil siedmiu kart ustawia 28, więc do porównania z inną liczbą
kart trzeba dobrać wspólny batch podzielny przez oba rozmiary partii.

Po udanym `--smoke` porównaj np. dwa profile dla tego samego modelu, seeda
i efektywnego batcha. W poniższym przykładzie testy wykonują się kolejno.

```bash
for n in 2 4; do
    python -m training.launch --model google/gemma-4-31B-it \
        --config training/configs/lora.yaml --hardware "training/hardware/fsdp-$n.yaml" \
        --benchmark-steps 20
done
```

Pomiar obejmuje trening z akumulacją, bez walidacji i zapisu wag. Porównaj
`train_samples_per_second`, `train_runtime` i `peak_memory_per_gpu_bytes`
w `summary.json`. Pamięć dotyczy alokacji PyTorch. Koszt w GPU-godzinach
oblicz jako czas w sekundach × liczba GPU / 3600. Przed pełnym treningiem
sprawdź też miejsce na checkpointy epok i eksport najlepszego modelu.

## Slurm

Skopiuj `slurm/cluster.env.example` do `slurm/cluster.env` i wpisz konto, partycję,
limit czasu, CPU i RAM. Ten lokalny plik jest ignorowany przez Git. Jeżeli węzeł
obliczeniowy używa innej architektury CPU, ustaw `ISTS_PYTHON` na interpreter
ze środowiska przygotowanego dla tego węzła.

```bash
source slurm/cluster.env
python -m training.launch --slurm --model google/gemma-4-31B-it \
    --hardware training/hardware/fsdp-4.yaml --config training/configs/lora.yaml \
    --chunks system --seeds 5 --dry-run
```

Usuń `--dry-run`, aby wysłać zadania. Slurm przydziela tyle GPU, ile wskazuje
profil, osobno dla każdego seeda. `--seeds 5` tworzy pięć zadań z seedami 42–46.
Do jednego przebiegu użyj `--seed 42`. Opcja `--pilot` uruchamia cztery
kombinacje rangi 16 lub 32 i learning rate 0.0001 lub 0.0002 przy seedzie 42.
Przy wznowieniu zachowaj profil, metodę i seed.

## Podgląd treningu w W&B

Domyślnie W&B jest wyłączone. Dodaj do polecenia treningu jedną z opcji.

- `--wandb online` wysyła metryki na bieżąco. Węzeł GPU musi mieć dostęp do
  internetu i danych logowania W&B. Przed wysłaniem zadania wykonaj `wandb login`
  w środowisku ze współdzielonym katalogiem domowym.
- `--wandb offline` zapisuje dane w `<katalog przebiegu>/wandb/`. W logu
  Slurma znajdź wiersz `Live sync`. Podane tam polecenie `wandb beta sync --live`
  możesz uruchomić w trakcie treningu na maszynie z internetem i dostępem do
  tego katalogu, po zalogowaniu do W&B.

Jeśli dostęp do plików masz tylko przez SSH, na Macu ustaw adres i ścieżkę
z wiersza `Live sync`. Poniższa pętla wymaga `rsync` z obsługą `--inplace`,
żeby W&B mogło czytać ten sam plik podczas kolejnych aktualizacji.

```bash
host=login@klaster
run=/sciezka/z/logu/wandb/offline-run-DATA-ID
mkdir -p ~/ists-sync
while rsync -rt --inplace "$host:$run" ~/ists-sync/; do sleep 15; done
```

Po pierwszym skopiowaniu w drugim terminalu na Macu, w środowisku z W&B,
uruchom poniższe polecenia z właściwą nazwą katalogu.

```bash
wandb login
wandb beta sync --live ~/ists-sync/offline-run-DATA-ID
```

Po zakończeniu synchronizacji zatrzymaj pętlę przez Ctrl+C. Przerwanie podglądu
nie zatrzymuje treningu. Po awarii zadania `--live` może nadal czekać na dane.

Domyślny projekt to `ists-finetuning`. Możesz go zmienić przez `WANDB_PROJECT`.
Tylko proces główny zapisuje metryki. Loss i learning rate pojawiają się po
pierwszym kroku i co pięć kroków, a F1 A, pozostałe F1 i liczba odrzuconych
odpowiedzi po każdej walidacji. Każdy seed ma osobny przebieg. Przy `--resume`
trening korzysta z checkpointu, a W&B tworzy nowy wpis z jego ścieżką.

## Dane i walidacja

Skrypt przygotowuje podział w pamięci. Aby obejrzeć przykłady bez GPU,
uruchom `uv run python -m training.prepare_data --chunks system`.
Pliki JSONL i lista identyfikatorów trafią do `training_runs/data/system/`.

Z 1836 par wyłączamy 4 pary obecne w teście oraz 16 ze sprzeczną oceną i typem
relacji. Oryginały w `data/` pozostają bez zmian. W każdej kategorii ziarno 42
wyznacza 128 podziałów grupujących powtórzone pary. Wybieramy podział
o liczebnościach relacji podstawowych najbliższych 10% ich liczby w kategorii.
Te same 1634 pary treningowe i 182 walidacyjne obowiązują dla wszystkich metod,
seedów treningowych i obu segmentacji.

Model dostaje ponumerowane słowa. Strata obejmuje tylko JSON odpowiedzi
i token końca tury. Po każdej epoce model generuje odpowiedzi dla walidacji.
Skrypt ocenia je łącznie przez oba ewaluatory Perla. Nieudana konwersja
daje puste dopasowanie dla danej pary. O wyborze checkpointu decyduje
najwyższe F1 Type + Score (no penalty). Przy remisie zostaje wcześniejsza epoka.

## Wyniki i wznowienie

Każdy przebieg trafia do `training_runs/<model>/<chunks>/<konfiguracja>/`
lub katalogu wskazanego przez `--output`. Pilotaże Slurma są w `training_runs/pilots/`.

- `run.json`, `split.json` i `prompt.txt` zawierają ustawienia, podział i instrukcję.
- `validation/step-*/` zawiera odpowiedzi, błędy, predykcje i miary po epoce.
- `checkpoint-*/` zawiera stan treningu. Powtórz polecenie z `--resume`, aby
  wznowić od ostatniego checkpointu. Przed pierwszym zapisem trening zaczyna się od nowa.
- `best/` zawiera najlepszy adapter albo pełny model. `summary.json` podaje wynik,
  czas, liczbę trenowanych parametrów i szczytową pamięć przydzieloną przez PyTorch.

## Test końcowy

Po wyborze konfiguracji uruchom model bazowy i wybrany adapter lub pełny model
na serwerze zgodnym z OpenAI API. Użyj osobnego aliasu i katalogu dla każdego modelu.
Wskaż ten sam tryb segmentacji, co w treningu.

```bash
uv run python evaluate_ists.py --model ALIAS --base-url http://localhost:8000/v1 \
    --prompt prompts/training/system/sft.json.txt --domain all \
    --temperature 0 --max-tokens 1024 --workers 8
```

Nazwa `sft.json.txt` włącza numerowanie słów w ewaluatorze.
Dla Gold Chunks podaj `prompts/training/golden/sft.json.txt`.
