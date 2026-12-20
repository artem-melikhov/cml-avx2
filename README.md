# CML

Учебная библиотека на C11: линейная регрессия, бинарная логистическая регрессия и K-means. Внутри используются плотные матрицы `double`, полный градиентный спуск и алгоритм Ллойда. Для `dot`, `axpy` и квадрата расстояния написаны AVX2-ядра под Linux x86-64. На остальных платформах работает C-реализация.

[Открыть в Google Colab](https://colab.research.google.com/github/artem-melikhov/cml-avx2/blob/main/examples/cml-demo.ipynb)

В [блокноте](examples/cml-demo.ipynb) можно запустить тесты, проверить все три модели на небольших примерах и сравнить время работы C и AVX2. Для запуска выберите среду с CPU и нажмите «Выполнить все». Первая ячейка проверит поддержку AVX2.

## Сборка

Нужны CMake 3.20+, компилятор C11 и Make или Ninja. Проверены GCC на Linux x86-64 и Apple Clang на macOS arm64. Сторонних библиотек машинного обучения нет. На Linux библиотека `libm` подключается автоматически.

```sh
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release -DCML_BUILD_EXAMPLES=ON
cmake --build build/release -j 2
ctest --test-dir build/release --output-on-failure
```

Для отладочной сборки используйте другой каталог и `-DCMAKE_BUILD_TYPE=Debug`.

| Параметр | По умолчанию | Что включает |
| --- | --- | --- |
| `BUILD_TESTING` | `ON` | Тесты CTest |
| `CML_BUILD_EXAMPLES` | `OFF` | Примеры трёх моделей |
| `CML_BUILD_BENCHMARKS` | `OFF` | Бенчмарки и профилирование фаз |
| `CML_ENABLE_AVX2` | `ON` | Ассемблер на поддерживаемой платформе |
| `CML_TEST_EMULATED_CPU` | `OFF` | Проверку fallback через `qemu-x86_64` |

Если на macOS не настроены инструменты сборки, установите Command Line Tools через `xcode-select --install`. При ошибке выбора SDK проверьте `xcrun --show-sdk-path`. Путь к установленному SDK можно передать через `-DCMAKE_OSX_SYSROOT=...`.

## Примеры

```sh
./build/release/examples/cml_example_linear_regression
./build/release/examples/cml_example_logistic_regression
./build/release/examples/cml_example_kmeans
```

[Линейная регрессия](examples/linear_regression.c) восстанавливает `y = 2*x + 1`. [Логистическая](examples/logistic_regression.c) выводит вероятность и класс, в том числе на пороге `0.5`. [K-means](examples/kmeans.c) печатает центры двух групп и назначения новых точек. Каждый файл можно использовать отдельно. Примеры проверяют статусы и освобождают память при успехе и при ошибке.

## Работа с библиотекой

Публичный заголовок: `#include <cml/cml.h>`. Признаки передаются матрицей `n × d`, цели или бинарные метки вектором длины `n`. Матрица хранится построчно. Для прогноза число строк может измениться, число признаков должно остаться прежним.

Объекты создаются через `create` и освобождаются парным `destroy`. Модель хранит собственные параметры, поэтому после `fit` обучающие данные можно освободить. При неудачном повторном обучении прежняя модель сохраняется. Ёмкость выходных буферов задаётся в элементах, не в байтах.

[Справочник API](docs/api.md) описывает функции и статусы. [Алгоритмы](docs/algorithms.md) содержат формулы, условия остановки и принятые ограничения.

## Установка

```sh
cmake --install build/release --prefix "$PWD/build/install"
cmake -S examples/consumer -B build/consumer -DCMAKE_PREFIX_PATH="$PWD/build/install"
cmake --build build/consumer -j 2
./build/consumer/example_linear_regression
```

В своём CMake-проекте:

```cmake
find_package(cml 0.1 CONFIG REQUIRED)
add_executable(my_program main.c)
target_link_libraries(my_program PRIVATE cml::cml)
```

Цель передаёт путь заголовков, требование C11 и зависимость от `libm`. Пример отдельного проекта находится в [examples/consumer](examples/consumer/CMakeLists.txt). Относительные каталоги установки позволяют перемещать префикс целиком.

## Выбор вычислительных ядер

`CML_BACKEND=scalar` выбирает C, `auto` и `avx2` используют AVX2 при поддержке CPU и ОС. По умолчанию действует `auto`. Если AVX2 недоступен, библиотека переходит на C. Бенчмарки при явном запросе `avx2` возвращают ошибку. Ассемблер можно отключить при сборке через `CML_ENABLE_AVX2=OFF`.

[Описание AVX2](docs/avx2.md), [проверки и санитайзеры](docs/testing.md).

## Измерения

Для сравнения на Linux x86-64 с AVX2 нужны также Python 3.9+ и CMake/CTest в `PATH`:

```sh
bash benchmarks/run-x86-comparison.sh --profiles
```

Скрипт собирает проект через CMake, запускает весь CTest, затем измеряет C и AVX2. Каталог с CSV, командами и журналами печатается при запуске. На macOS можно проверить C-путь:

```sh
python3 benchmarks/run_experiments.py --scalar-only --quick --profiles
```

`--quick` проверяет сценарий запуска. Его времена не используются для выводов о производительности. [Методика и исходные результаты](docs/benchmarks.md) описывают полный прогон.

На Linux x86-64 в Colab (Xeon @ 2.20 GHz, GCC 13.3.0) для обучения `8192 × 128` и прогноза `4096 × 128` получено следующее ускорение относительно C:

| Модель | Обучение | Прогноз |
| --- | ---: | ---: |
| Линейная регрессия | 2.61× | 3.66× |
| Логистическая регрессия | 2.40× | 2.92× |
| K-means | 3.85× | 4.66× |

Это медианы трёх серий на одной облачной машине. На малых данных выигрыш менее устойчив: один прогон малого linear fit дал 0.88×. Полные диапазоны приведены в отчёте.

Результаты замеров и методика приведены в [отчёте](docs/benchmarks.md).
