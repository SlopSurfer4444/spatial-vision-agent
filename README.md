# Spatial Vision Agent

Локальные измерения по изображениям, видео и 3D-сценам для мультимодальных агентов. Две независимые среды Windows для MoGe-3 и Depth Anything 3, готовый скилл Codex и цикл коррекции в Blender.

**[Протокол агента](spatial-vision/SKILL.md) · [Как разбирать детали](spatial-vision/references/detail.md) · [Подбор формы в Blender](spatial-vision/references/refine.md) · [Замеры и ограничения](spatial-vision/references/evidence.md)**

## Быстрая проверка без весов

Нужны Git, доступ к этому репозиторию и Blender в PATH. Команды для PowerShell. Если Blender вне PATH, замените blender на путь к blender.exe через оператор &.

```powershell
git clone https://github.com/SlopSurfer4444/spatial-vision-agent.git
Set-Location spatial-vision-agent
blender -b --factory-startup --disable-autoexec --python-exit-code 1 --python spatial-vision/scripts/refine.py -- --demo --out work/demo
Get-Content work/demo/report.json
```

Скрипт строит две эталонные проекции стыка, сдвигает его, подбирает значение ключа формы и повторно рендерит лучший вариант. Ожидается значение 0,625. Откройте work/demo/best.blend. В отчёте видны принятые и отклонённые пробы. Для повторного запуска укажите новую папку.

## Установка на Windows x64

Тестовая конфигурация — NVIDIA GeForce RTX 3070 Laptop 8 ГБ, 32 ГБ RAM, Python 3.12.13, uv 0.11.7, PyTorch 2.14.1+cu130, triton-windows 3.6.0.post26, Blender 5.2.2. Для инференса нужен драйвер NVIDIA с поддержкой сборки CUDA 13.0. Проверьте nvidia-smi, git --version и uv --version. При отсутствии инструментов установите [Git](https://git-scm.com/download/win) и [uv](https://docs.astral.sh/uv/getting-started/installation/). Выберите короткий путь с запасом места для исходников, двух окружений, кэша и весов. WSL для этого варианта не нужен.

```powershell
# Из корня клонированного репозитория
.\install.ps1 -Giant -InstallSkill
.\install.ps1 -Giant -CheckOnly
```

- По умолчанию хранилище находится в $HOME/spatial-vision. Без -Giant загружаются два Large, около 3,13 ГБ. С -Giant загружаются все четыре модели, около 13,55 ГБ без окружений. Для установки без весов есть -SkipWeights.
- Установщик запускает Git и uv, закрепляет коммиты исходников и версии пакетов из requirements, проверяет зависимости, CUDA и импорты, скачивает файлы с указанных ревизий Hugging Face и сверяет SHA-256 по [манифесту](models.json). Существующие веса проверяются без скачивания. При несовпадении проверьте файл и перенесите повреждённую копию перед повторным запуском.
- -InstallSkill копирует spatial-vision в $HOME/.codex/skills и отказывается перезаписывать существующий скилл. Для обновления сначала сравните локальные изменения. В новом чате используйте $spatial-vision. Вызов CLI напрямую доступен без установки скилла.
- -CheckOnly проверяет обе среды и выбранные веса без установки. При отдельном хранилище задавайте переменную ниже для каждого нового сеанса и для процесса, запускающего агента. Установщик ничего не прописывает в системный PATH.

```powershell
$env:SPATIAL_VISION_ROOT = 'D:\vision'
.\install.ps1 -Root $env:SPATIAL_VISION_ROOT -Giant
```

При переносе уже скачанных весов сохраните дерево weights/<владелец>/<модель>. Чтобы получить один вариант, запустите в Python 3.12 команду `python weights.py --models mg`. Для проверки добавьте --check. В репозитории отсутствуют бинарные веса, чужие сцены, кадры заказчика и кэши.

## Первое измерение

Укажите существующие фото одного предмета. Имена выходных файлов содержат модель, разрешение или число токенов и индекс. Все команды запускаются из корня репозитория. При нестандартном пути сначала задайте SPATIAL_VISION_ROOT.

```powershell
$root = if ($env:SPATIAL_VISION_ROOT) { $env:SPATIAL_VISION_ROOT } else { "$HOME/spatial-vision" }
$py = "$root/moge-env/Scripts/python.exe"
$vision = 'spatial-vision/scripts/vision.py'
& $py $vision ml front.jpg --size 3600 --steps 5 --out work/detail
& $py $vision dl left.jpg front.jpg right.jpg --size 588 --out work/views
& $py $vision section work/detail/ml3600_00.npz --x 100 --rows 20 80
& $py $vision boundary front.jpg --guide 100 20 105 80 --mg work/detail/ml3600_00.npz --csv work/seam.csv
& $py -B -m unittest discover -s tests -v
```

Координаты демонстрационные. Для boundary укажите центр видимого тёмного шва в исходных пикселях. Оболочка запускает выбранную модель отдельным процессом. Дождитесь его завершения перед другой моделью. Веса читаются локально. Для каждого нового опыта используйте свободные пути. NPZ содержит пути к исходным изображениям в metadata, учитывайте это при передаче.

| Команда | Когда применять |
|---|---|
| ml / mg | MoGe-3 Large / Giant. Независимые прогнозы глубины, точек, нормалей, маски и камеры. Старт с 3600 токенов и 5 уточнений |
| dl / dg | DA3 Large / Giant 1.1. Совместное наблюдение сцены. Старт с 588 на нескольких фото, 1008 на одном. Поля включают depth, conf, intrinsics, extrinsics |
| section / boundary | Профиль глубины и нормалей, центр, ширина и контраст шва |
| tracks | Извлечение кадров непрерывного плана и сравнение репроекции DA3 с гомографией |
| drift / turns | Проверка смещения деталей и поворота нормалей при другом освещении или генерации |
| extents | Сравнение центров, высоты и ширины видимых деталей по [рамкам в каждом ракурсе](spatial-vision/references/refine.md) |
| contours | [Сравнение силуэтов с фото](spatial-vision/references/contours.md) по участкам с проверкой камеры и позы по метаданным |
| crops / nest | Привязка вырезов к общему кадру, согласованная поправка рельефа в заданных областях |
| surface.py / gap_test.py | Сечения, отражённые полосы и проверка неоднозначности глубины внутри Blender |
| refine.py | Один относительный ключ формы, фиксированные камеры, повторный рендер, отклонение ухудшений и сохранение лучшей копии |

Для дополнительных команд выполните `& $py $vision tracks --help` или замените tracks нужной командой. У Giant проверяйте память на конкретных изображениях. Пик выделений PyTorch не включает всю VRAM. Дополнительный gsplat в сборку не входит, предупреждение DA3 относится к рендеру 3D Gaussian Splatting.

## Что именно автоматизировано

Агент сопоставляет общий вид с вырезами, выбирает границы и предлагает управляемую поправку. Blender перебирает значения одного заданного параметра. Первая камера задаёт критерий, другие могут отклонить шаг. Независимую проверку лучше делать по дополнительной фотографии вне оптимизации. Цикл сам не строит произвольную топологию по фото. Положение тёмной линии не определяет физическую глубину зазора.

## Происхождение моделей

[MoGe](https://github.com/microsoft/MoGe/tree/7ff472ddecc2f05fa2efc5396337b3e0de5f7247) и [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4) устанавливаются из исходных репозиториев. Для каждой модели ниже указана метка из сохранённой карточки на закреплённой ревизии.

| Веса | Метка |
|---|---|
| [MoGe-3 Large](https://huggingface.co/microsoft/moge-3-vitl/tree/cad1078e31a8f138e2d36af43f456832294eb814) и [Giant](https://huggingface.co/microsoft/moge-3-vitg/tree/338f3b634fe6f67af2481d74e923542ff994c57d) | CC BY-NC-SA 4.0 |
| [DA3 Large 1.1](https://huggingface.co/depth-anything/DA3-LARGE-1.1/tree/0e109ae307c5982f319a67cf6f9f99ccdc0ec97c) | Apache-2.0 в метаданных. В таблице исходного проекта при проверке была другая отметка CC BY-NC 4.0 |
| [DA3 Giant 1.1](https://huggingface.co/depth-anything/DA3-GIANT-1.1/tree/72ee9f89ce4e50d704e9d55ee9c646ec8dc25a19) | CC BY-NC 4.0 |

Перед коммерческим применением отдельно уточните условия конкретных весов, особенно DA3 Large. Публикация инструментария не меняет лицензии исходных проектов.
