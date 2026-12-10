import logging
import sys


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure concise console logging for the `app` logger hierarchy once."""
    app_logger = logging.getLogger("app")
    app_logger.setLevel(level)
    if not app_logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(
            logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s")
        )
        app_logger.addHandler(handler)
    app_logger.propagate = False
    return app_logger
