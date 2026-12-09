"""Chinese text for standard Qt buttons, file pickers, and editing menus."""

from PySide6.QtCore import QLibraryInfo, QTranslator


def install_chinese_qt(app) -> None:
    translator = QTranslator(app)
    directory = QLibraryInfo.path(QLibraryInfo.LibraryPath.TranslationsPath)
    if translator.load("qtbase_zh_CN.qm", directory):
        app.installTranslator(translator)
