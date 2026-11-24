"""Проверки отображения CLI progressbar в терминале и pipe-режиме."""

from __future__ import annotations

import io
import unittest
from unittest.mock import patch

from main import ConsoleProgressReporter


class _OutputStream(io.StringIO):
    """Тестовый stdout с управляемым признаком интерактивного терминала."""

    def __init__(self, is_tty: bool) -> None:
        super().__init__()
        self._is_tty = is_tty

    def isatty(self) -> bool:
        return self._is_tty


class ConsoleProgressReporterTests(unittest.TestCase):
    """Проверить формат progressbar для TTY и Tee-Object."""

    def test_pipe_mode_emits_each_progress_update_as_a_line(self) -> None:
        stream = _OutputStream(is_tty=False)
        with patch("main.sys.stdout", stream):
            reporter = ConsoleProgressReporter()
            reporter("single_de", 0, 102)
            reporter("single_de", 1, 102)

        # Не используем splitlines(): ANSI-последовательность содержит ``\r``
        # как управляющий символ возврата курсора, а не разделитель записей.
        lines = stream.getvalue().split("\n")[:-1]
        self.assertEqual(len(lines), 2)
        self.assertIn("Fast DE по чистым порошкам", lines[0])
        self.assertIn("0/102", lines[0])
        self.assertIn("\x1b[1A\r\x1b[2K", lines[1])
        self.assertIn("1/102", lines[1])

    def test_tty_mode_keeps_single_line_progressbar(self) -> None:
        stream = _OutputStream(is_tty=True)
        with patch("main.sys.stdout", stream):
            reporter = ConsoleProgressReporter()
            reporter("single_de", 0, 102)
            self.assertNotIn("\n", stream.getvalue())
            reporter.finish()

        self.assertTrue(stream.getvalue().endswith("\n"))


if __name__ == "__main__":
    unittest.main()
