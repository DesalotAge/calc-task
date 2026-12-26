"""Команды запуска примеров и тестов из корня проекта."""

import argparse
from pathlib import Path
import subprocess
import sys


def _run(script_name):
    parser = argparse.ArgumentParser(description="Запуск задачи по её номеру.")
    parser.add_argument("task", type=int, choices=range(1, 9), help="Номер задачи")
    arguments = parser.parse_args()

    task_directory = Path(__file__).resolve().parent / str(arguments.task)
    result = subprocess.run(
        [sys.executable, str(task_directory / script_name)],
        cwd=task_directory,
        check=False,
    )
    return result.returncode


def example():
    """Запустить example.py выбранной задачи."""
    return _run("example.py")


def test():
    """Запустить test.py выбранной задачи."""
    return _run("test.py")
