# SM75 Quant Studio

Графический конвертер для Windows x64. Работает локально. Перетащите папку Hugging Face, файл safetensors или GGUF в окно, выберите метод и проверьте путь записи. Можно также перетащить файл на EXE. Программа определяет семейство по конфигурации, заголовку и структуре тензоров. Имя файла для распознавания не требуется.

![Окно приложения](studio.png)

## Начало работы

1. Распакуйте весь архив в доступную для записи папку. Запустите **SM75 Quant Studio.exe**. Оставьте папки `_internal`, `profiles`, `engines` и `work` рядом с ним.
2. Выберите источник. Для многотомной модели Hugging Face нужны все части, индекс, конфигурация и токенизатор. Сохраняйте исходное имя папки для воспроизводимости метаданных.
3. Выберите метод. Для Dense Mixed на Qwen3 программа рассчитает размер до запуска. В настройках можно выбрать собственный [профиль](profiles/qwen3-dense-v1.json), число потоков CPU и папку среды для дополнительных методов.
4. Нажмите «Конвертировать». Программа создаст модель и рядом JSON с SHA-256, временем и размерами. Она не перезаписывает существующие файлы. Подробности и ошибки доступны в журнале.

Готовая сборка содержит движок Dense и CPU-утилиту llama-quantize. Без отдельного Python доступны Dense Mixed из HF и GGUF, а также Q5_K_M и Q8_0 из исходных GGUF. Для остальных путей нужна среда ниже. Веса моделей в поставку не входят.

## Поддержка

| Вход | Результат | Ограничения |
|---|---|---|
| Плотная Qwen3, HF или GGUF | Dense Mixed GGUF | Стандартная конфигурация, BF16, F16 или F32. Для HF нужен штатный токенизатор |
| Плотная Qwen3 или Gemma 4 | Q5_K_M или Q8_0 GGUF | Стандартные профили llama.cpp. При прямом импорте HF записывается временный BF16 GGUF |
| Gemma 4 с vision, HF | Отдельный проектор BF16 | Режим mmproj, необходимы файлы препроцессора. Проверка на полной Gemma 4 31B ещё не выполнена |
| Qwen3-4B и Qwen3-4B-Instruct-2507 | INT8 CR, W4A4 CR в safetensors | Только проверенные исходные BF16 по SHA-256. Нужен совместимый загрузчик ConvRot. На Instruct W4A4 прошёл 1 из 12 прежних тестов |
| Krea 2 | INT8 CR, W4A4 CR в safetensors | 256 линейных матриц. Поддерживается проверенный вариант BackTo2K с 224 масштабами FP8 |
| WAN 2.2 TI2V 5B | INT8 CR в safetensors | 306 матриц. Требуются отдельные веса диффузионной модели |
| Энкодер Qwen3-VL 4B scaled FP8 | INT8 CR в safetensors | 252 матрицы, ширина 2560. Визуальные тензоры сохраняются |
| ComfyUI GGUF с метаданными Q8_CR | Native INT8 в safetensors | Перепаковка без повторного квантования |
| Qwen3-4B и Instruct-2507 | Экспериментальные TQ6/7 | Базовая модель с INT8 CR attention в safetensors, Instruct в специальном GGUF. Для инференса нужны соответствующие загрузчики |

При неподдерживаемой архитектуре или повторном квантовании обычного GGUF программа блокирует запуск. W4A4 и TQ помечены как экспериментальные. Все профили фиксированы. Автоматический выбор точности для отдельных слоёв в эту версию не входит.

## Дополнительная среда

Для существующей установки в настройках укажите корень проекта, где есть `work/runtime/Scripts/python.exe` и `vendor/llama.cpp`. Используйте только свою доверенную среду. Для отдельной установки из архива нужны PowerShell 7.3+, Git, uv и Python 3.12 x64 с PyTorch. Проверено на PyTorch 2.12.1+cu130 для RTX 2070 Super. Для ConvRot на GPU нужна сборка с CUDA и поддержкой SM75. Импорт Qwen3-VL и перепаковка Q8_CR работают на CPU.

В папке с EXE выполните команду, указав свой Python с PyTorch.

```powershell
pwsh -NoProfile -File .\setup.ps1 -OnlyRuntime -Python "C:\path\to\python.exe"
```

Сценарий установит Python-зависимости в отдельную среду с доступом к имеющемуся PyTorch. Для TQ добавьте `-Trellis`. Эта опция требует MSVC, CUDA Toolkit 13, загружает исходники Strata и Agention Gyro, а также первые 16 МиБ эталонного GGUF для чтения метаданных трансформации. Обычная конвертация не требует сети.

## Сборка из исходников

Нужны PowerShell 7.3+, Git, uv, CMake, Ninja и Visual Studio 2022 Community с C++. Если путь к Visual Studio отличается, измените его в сценариях сборки. Запускайте команды из корня проекта.

```powershell
pwsh -NoProfile -File .\setup.ps1
.\.venv\Scripts\python.exe studio.py
pwsh -NoProfile -File .\package.ps1
```

Добавьте `-Runtime` к setup.ps1 для расширенных методов. Опция `-Trellis` также устанавливает расширенную среду. Пакет приложения записывается в `dist/SM75 Quant Studio`. Внешняя среда и веса в него не копируются.

## Командная строка и тесты

Вызов без `--mode` выводит результат анализа без записи весов.

```powershell
.\.venv\Scripts\python.exe convert.py "F:\models\Qwen3-4B-Instruct-2507"
.\.venv\Scripts\python.exe convert.py "F:\models\Qwen3-4B-Instruct-2507" --mode dense --threads 4
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe -m tests.gui_smoke
.\work\runtime\Scripts\python.exe tests/check_cuda.py
.\.venv\Scripts\python.exe -m tests.check_bundle "dist\SM75 Quant Studio\SM75 Quant Studio.exe" --cuda
```

Для проверки ранее полученного Dense можно использовать `python engines/dense.py --verify model.gguf --expect-sha256 HASH`. Сверяйте с [контрольным файлом](profiles/verification.json) только для той же версии модели, имени папки и профиля. SHA-256 в отчёте служит для последующей сверки файла. Оценка качества ответов или изображений выполняется отдельно.

Условия использования зависимостей приведены в [NOTICE.md](NOTICE.md).
