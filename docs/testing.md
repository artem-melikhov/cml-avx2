# Проверки

Тесты запускаются через CTest:

```sh
cmake -S . -B build/debug -DCMAKE_BUILD_TYPE=Debug -DCML_BUILD_EXAMPLES=ON
cmake --build build/debug -j 2
ctest --test-dir build/debug --output-on-failure
```

В обычной Linux-сборке зарегистрировано 14 тестовых сценариев, на macOS 13. При включении примеров добавляются ещё три. Одна программа может запускаться с разными параметрами: например, dispatch проверяется в режимах scalar, auto и avx2. Поэтому число сценариев CTest не равно числу тестовых программ.

| Группа CTest | Что проверяет |
| --- | --- |
| `unit` | Векторы, матрицы, линейная алгебра, линковка через публичный заголовок |
| `api` | Обучение, прогноз, вызов до fit, повторное обучение, ошибки аргументов и сохранение модели |
| `kernels` | Выбор реализации, нулевые длины, SIMD-хвосты, смещения и сравнение C/AVX2 |
| `numerical` | Все веса и прогнозы, вероятности и порог 0.5, центры и группы K-means |
| `memory` | Защищённые страницы и отказы выделения памяти |
| `examples` | Запуск трёх примеров, если они включены при сборке |
| `fallback` | Запуск AVX2-бинарника под CPU QEMU без AVX2, если включён соответствующий параметр |

Например, только проверки памяти: `ctest --test-dir build/debug -L memory --output-on-failure`.

## C и AVX2

```sh
CML_BACKEND=scalar ctest --test-dir build/debug --output-on-failure
CML_BACKEND=avx2 ctest --test-dir build/debug --output-on-failure
```

Dispatch-тесты сами задают backend, а сравнение моделей обучает обе версии по очереди. На ARM и при `CML_ENABLE_AVX2=OFF` три проверки AVX2 возвращают код 77 и помечаются как `Skipped`. Это ожидаемый пропуск, остальные проверки выполняются.

Для редукций допускается `|a-b| <= 1e-11 + 1e-12*|b|`, для результатов обучения `1e-10 + 1e-9*|b|`. Классы и назначения после сопоставления центров должны совпадать точно. Это проверка на фиксированных наборах: произвольная точка очень близко к границе решения может получить другой класс из-за округления.

## Память и ошибки

Linux-тест `allocation_failure_test.c` через линкерные `--wrap=malloc` и `--wrap=calloc` отклоняет по очереди каждое выделение памяти в fit. Проверяются статус OOM, сохранение параметров, `fit_info` и выходных буферов. Частично выделенные ресурсы должны освобождаться. В коде библиотеки нет подмены функций выделения памяти.

`guard_pages_test.c` размещает массивы у начала или конца доступных страниц, соседние страницы имеют `PROT_NONE`. Входы редукций и x у axpy доступны только для чтения. Для y проверяются записи, включая точное совпадение x/y и нулевую длину с недоступными указателями. Это обнаруживает выходы ассемблера за границы, которые не видит ASan.

Сборка с AddressSanitizer и UndefinedBehaviorSanitizer:

```sh
cmake -S . -B build/sanitized -DCMAKE_BUILD_TYPE=Debug \
  '-DCMAKE_C_FLAGS=-fsanitize=address,undefined -fno-omit-frame-pointer' \
  '-DCMAKE_EXE_LINKER_FLAGS=-fsanitize=address,undefined'
cmake --build build/sanitized -j 2
ctest --test-dir build/sanitized --output-on-failure
```

На Linux для проверки утечек можно задать `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1`. В использованном Apple runtime LeakSanitizer недоступен. Текущая C-часть имеет покрытие gcov 546/572 строк (95.45%) и 322/372 ветвей (86.56%). Ассемблер в эти числа не входит.

## Процессор без AVX2

На Linux x86-64 с установленным `qemu-x86_64`:

```sh
cmake -S . -B build/fallback -DCMAKE_BUILD_TYPE=Release -DCML_TEST_EMULATED_CPU=ON
cmake --build build/fallback -j 2
ctest --test-dir build/fallback -L fallback --output-on-failure
```

Добавляются пять сценариев для SandyBridge и Nehalem. Они проверяют тот же бинарник с ASM: отсутствие доступной AVX2-таблицы, выбор C даже при запросе avx2 и работу моделей. Это проверка совместимости в эмуляции, не измерение скорости.

Версия с AVX2 axpy прошла матрицу macOS/Linux, scalar/avx2, без ASM, санитайзеров и QEMU. Число 195 в [сводке](../benchmarks/results/linux-x86_64/2026-12-16/validation-summary.json) означает сумму успешных запусков по конфигурациям, а не 195 разных тестов. Сводка включена в результаты эксперимента. Новые журналы создаются при запуске CTest.

Сверка CSV и коэффициентов в Python-сценарии проверяется отдельно:

```sh
python3 -m unittest discover -s tests -p '*_test.py' -v
```

Эти проверки отклоняют неполные и дублирующиеся результаты, несовпадение контрольных сумм и нечисловые либо неположительные времена. Для сборки самой библиотеки Python не нужен.
