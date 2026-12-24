# Происхождение кода

SM75 Quant Studio объединяет локальные конвертеры и добавляет определение моделей, единый запуск заданий, графический интерфейс и проверки результата. Веса и производные данные моделей не входят в репозиторий.

- Адаптированы собственные экспериментальные скрипты и [sm75-quant-lab](https://github.com/Lotargo/sm75-quant-lab/tree/54f401dc9bc554dba410c1a9dbde990c23e5ef61). Изменены пути, проверки и вызовы из приложения. Лицензия и уведомления второго проекта лежат в `licenses/`.
- [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/a8c760a84ee9d7b03c67db474e3a5a96582e0760) предоставляет ggml-base, llama-quantize и импорт Hugging Face. Лицензия MIT.
- Для экспериментального TQ используются отдельно собираемые [Strata](https://github.com/Niko1221/Strata/tree/715c2c3b1d19d4b87b1a930e20a3286d25765d11) и [Agention Gyro](https://gitlab.com/agentionai-group/agention-gyro/-/tree/587a5269848eb07996c9c1433f9ad638604eb4d8). Сценарий сборки адаптирует энкодер Strata с HIP на CUDA. Заголовок Gyro-S загружается только при настройке TQ.
- Интерфейс использует динамические библиотеки [Qt](https://download.qt.io/archive/qt/6.9/6.9.3/single/) и [PySide6 Essentials](https://code.qt.io/cgit/pyside/pyside-setup.git/tree/?h=v6.9.3) 6.9.3. Исходные тексты Qt и PySide доступны по ссылкам. Библиотеки можно заменить в каталоге _internal. Условия LGPLv3 и GPLv3 приложены в licenses. Исходники сторонних библиотек не модифицировались.
- Поддержка CUDA и safetensors использует отдельно устанавливаемые PyTorch, comfy-kitchen и safetensors. Распределение Q8_CR соответствует соглашениям ComfyUI-GGUF. В сборку Windows также входят Python и загрузчик PyInstaller. Их уведомления добавляются при упаковке.
