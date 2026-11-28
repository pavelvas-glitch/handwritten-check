"""Remove a work from the active project while retaining its local files."""

from uuid import uuid4

import core


def remove_work(project: core.Project, work: core.Work) -> None:
    with core.LOCK:
        if work.path.parent != project.works_dir or work.path.is_symlink():
            raise ValueError('Работа не принадлежит этой проверке.')
        if core.is_busy(work):
            raise ValueError('Сначала остановите обработку работы.')
        if not (work.path / 'work.json').is_file():
            raise ValueError('Работа уже удалена или перемещена.')
        archive = project.path / 'removed_works'
        archive.mkdir(exist_ok=True)
        work.path.rename(archive / f'{work.path.name}-{uuid4().hex[:10]}')
