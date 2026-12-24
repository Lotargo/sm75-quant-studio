# SM75 Quant Studio

[English](README.md) · **Русский** · [Проверки](VALIDATION.md) · [Лицензия Apache-2.0](LICENSE) · [Уведомления](NOTICE.md) · [Бенчмарки](https://github.com/Lotargo/sm75-quant-lab)

Локальный графический и консольный конвертер весов для **Windows x64**, ориентированный на видеокарты **NVIDIA Turing (SM75, 8 ГиБ VRAM)** и совместимые среды `llama.cpp` / `ComfyUI`.

Перетащите папку Hugging Face, файл `.safetensors` или `.gguf` в окно (или прямо на EXE), выберите метод и проверьте путь сохранения. Приложение определяет архитектуру по конфигурации, заголовку и структуре тензоров, не опираясь на имя файла.

![Окно приложения](studio.png)

## Возможности

- **Единый конвейер с проверками:** каждый файл пишется через временную стадию, проходит проверку заголовка, типов/форм и контрольной суммы `SHA-256`, а рядом сохраняется JSON-отчёт. Существующие файлы не перезаписываются.
- **Прямой импорт без лишнего переквантования:**
  - `Qwen3-VL 4B`: прямой вход `BF16`, `FP32` и `FP8 scaled` -> `INT8 ConvRot` с нормализацией ключей `model.language_model.* -> model.*`. Опция `--keep-f32-embed` оставляет `embed_tokens` и невизуальные нормы в `F32`, переводя визуальную башню в `BF16`. Режим `W4A4` для `Qwen3-VL` намеренно заблокирован (ошибка весов `23.74%`, кондиционирования `53.36%` на 7 блоках и `95.72%` на tap 5).
  - `Krea 2` и `WAN 2.2`: опция `--bake-lora` с `--lora-strength` потоково сливает ComfyUI LoRA (`lora_down`/`lora_up`, поддержка `.alpha` и метаданных `alpha`/`rank`) в `FP32` прямо перед квантованием в `W4A4` / `INT8 ConvRot`, убирая патчи `lowvram` во время генерации.
- **Честные ограничения:** экспериментальные и неподтверждённые маршруты помечаются явно; неизвестные архитектуры и повторное квантование обычных GGUF отклоняются.

## Поддержка моделей

| Вход | Выход | Примечания |
|---|---|---|
| `Qwen4-35B-A3B` (`trunk40 UD-IQ4_XS`) | Dense Mixed для Strata | Нужны подготовленные BF16 (`engines/qwen4_source.py`) и исходный trunk |
| Плотная `Qwen3` (HF или GGUF) | Dense Mixed GGUF | `BF16`, `F16` или `F32`; для HF нужен штатный токенизатор |
| Плотная `Qwen3` или `Gemma 4` | `Q5_K_M` или `Q8_0` GGUF | Стандартные профили `llama.cpp` |
| `Gemma 4` с vision (HF) | Проектор `BF16` (`mmproj`) | Нужны файлы препроцессора; полная `Gemma 4 31B` ещё не проверена |
| `Qwen3-4B` и `Qwen3-4B-Instruct-2507` | `INT8 CR`, `W4A4 CR` (`safetensors`) | Проверенные исходные BF16 по SHA-256; на `Instruct` W4A4 прошёл `1/12` тестов |
| `Krea 2` (256 линейных матриц) | `INT8 CR`, `W4A4 CR` (`safetensors`) | `BF16`/`FP16`/`F32`/`scaled FP8` (224 масштаба); опциональное запекание LoRA (`--bake-lora`) |
| `WAN 2.2 TI2V 5B` (306 матриц) | `INT8 CR` (`safetensors`) | Отдельные веса диффузионной модели |
| Энкодер `Qwen3-VL 4B` (`BF16`, `FP32`, `FP8 scaled`) | `INT8 CR` (`safetensors`) | 252 языковые матрицы; `--keep-f32-embed` для `FP32`; `W4A4` заблокирован |
| ComfyUI GGUF (`Q8_CR`) | Native `INT8` (`safetensors`) | Перепаковка без повторного квантования |
| `Qwen3-4B` и `Instruct-2507` | Экспериментальные `TQ6/7` | Требуются совместимые загрузчики и отдельная сборка CUDA |

## Начало работы (готовая сборка Windows)

1. Распакуйте весь архив в доступную для записи папку и запустите **SM75 Quant Studio.exe**. Оставьте `_internal`, `profiles`, `engines`, `licenses` и `work` рядом с ним.
2. Выберите файл или полную папку модели Hugging Face (все шарды, индекс, `config.json`, токенизатор).
3. Выберите метод. Для `Dense Mixed` на `Qwen3` итоговый размер рассчитывается до запуска. В «Настройках» можно указать собственный [профиль](profiles/qwen3-dense-v1.json), число потоков CPU и путь к среде конвертации.
4. Нажмите «Конвертировать». Рядом с результатом сохранится JSON-отчёт с `SHA-256`, временем и размером.

Из коробки (без отдельного Python) работают `Dense Mixed` из HF и GGUF, а также `Q5_K_M` / `Q8_0` из исходных GGUF. Веса моделей в поставку не входят.

## Дополнительная среда (ConvRot, Qwen3-VL, Q8_CR, TQ)

Для расширенных путей укажите в «Настройках» корень установки, где есть `work/runtime/Scripts/python.exe` и `vendor/llama.cpp`. Для автономной установки из архива нужны PowerShell 7.3+, Git, `uv` и Python 3.12 x64 с PyTorch (проверено на `PyTorch 2.12.1+cu130` / `2.13.0+cu130` на RTX 2070 Super):

```powershell
pwsh -NoProfile -File .\setup.ps1 -OnlyRuntime -Python "C:\path\to\python.exe"
```

Сценарий ставит зависимости в изолированное окружение поверх указанного PyTorch. Для экспериментального `TQ` добавьте `-Trellis` (потребуются MSVC и CUDA Toolkit 13). Обычная конвертация работает без сети.

## Использование из командной строки

Вызов без `--mode` проверяет модель и печатает совместимые методы без записи файлов:

```powershell
# Анализ и базовая конвертация Dense Mixed
.\.venv\Scripts\python.exe convert.py "C:\models\Qwen3-4B-Instruct-2507"
.\.venv\Scripts\python.exe convert.py "C:\models\Qwen3-4B-Instruct-2507" --mode dense --threads 4

# Прямая конвертация Qwen3-VL 4B FP32 -> INT8 с сохранением embed_tokens и норм в F32
.\work\runtime\Scripts\python.exe engines\convert_encoder.py qwen3vl_fp32.safetensors qwen3vl-INT8.safetensors --keep-f32-embed

# Запекание ComfyUI LoRA в FP32 на GPU прямо перед квантованием Krea 2 в W4A4 ConvRot
.\work\runtime\Scripts\python.exe engines\quantize.py moody_bf16.safetensors moody-4step-W4A4.safetensors --architecture krea2 --format w4a4 --bake-lora krea2_turbo_4step_comfyui.safetensors --lora-strength 1.0 --device cuda
```

Те же флаги `--keep-f32-embed`, `--bake-lora` и `--lora-strength` доступны и через диспетчер `convert.py`. Для проверки готового Dense-файла используйте `python engines/dense.py --verify model.gguf --expect-sha256 HASH` (сверка с [verification.json](profiles/verification.json) применима только для той же версии модели, имени папки и профиля).

## Qwen4-35B-A3B в Strata

Экспериментальный режим `Dense Mixed · Qwen4` принимает подготовленный `trunk40.gguf` (`UD-IQ4_XS`, 40 слоёв) из Strata и создаёт отдельный GGUF с плотными матрицами. Рядом с trunk нужна папка `mixed` с исходными BF16-матрицами из [официальной модели](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8):

```powershell
python engines/qwen4_source.py "C:\models\qwen4\mixed"
python convert.py "C:\models\qwen4\trunk40.gguf" --mode q4dense --output "C:\models\qwen4\dense-mixed-v1.gguf"
```

Загрузчик скачивает только диапазоны 121 нужной матрицы (`1 730 150 400` байт) и проверяет их контрольные суммы. Полученный файл указывается в Strata через `--native-dense-gguf` и `--embd-gguf`, оставляя `--native` на исходном trunk. Подробности: 10 слоёв полного внимания и gate/up общего эксперта переводятся в `Q5_K`, входные эмбеддинги в `Q6_K`, остальные 780 тензоров копируются без переквантования.

## Сборка из исходников и тесты

Нужны PowerShell 7.3+, Git, `uv`, CMake, Ninja и Visual Studio 2022 Community (C++):

```powershell
pwsh -NoProfile -File .\setup.ps1
.\.venv\Scripts\python.exe studio.py
pwsh -NoProfile -File .\package.ps1
```

Добавьте `-Runtime` к `setup.ps1` для расширенных методов (или `-Trellis` для TQ). Пакет записывается в `dist/SM75 Quant Studio`.

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_dense tests.test_qwen4 tests.test_studio -v
.\.venv\Scripts\python.exe -m tests.gui_smoke
.\work\runtime\Scripts\python.exe -u tests\check_cuda.py
.\.venv\Scripts\python.exe -m tests.check_bundle "dist\SM75 Quant Studio\SM75 Quant Studio.exe" --cuda
```

## Лицензия и сторонние компоненты

Исходный код проекта распространяется под лицензией [Apache-2.0](LICENSE). Условия использования зависимостей (`llama.cpp`, `Qt`/`PySide6` LGPLv3/GPLv3, `Strata`, `Agention Gyro`, `sm75-quant-lab`) и динамически заменяемые библиотеки в `_internal` описаны в [NOTICE.md](NOTICE.md) и каталоге `licenses/`.

## Связанные репозитории

- [sm75-quant-lab](https://github.com/Lotargo/sm75-quant-lab/blob/main/README.ru.md) - результаты измерений на RTX 2070 Super и облачных T4/L4 (включая прямое сравнение `Qwen3-VL` `BF16`/`FP32 -> INT8`, 6 VAE и запечённую 4-step `W4A4`).
- [ComfyUI-Krea2-SM75](https://github.com/Lotargo/ComfyUI-Krea2-SM75) - runtime-ускорение Krea 2 на NVIDIA Turing (SM75) с точным совпадением RGB.
- [sm75-llm-lab](https://github.com/Lotargo/sm75-llm-lab) - архив экспериментов по `Qwen3`/`Qwen4` и скрипты `krea2-fast-sm75`.
