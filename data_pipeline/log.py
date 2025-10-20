import logging

def get_logger(level = logging.INFO):
    logging.basicConfig(format = '%(asctime)s - %(name)s: %(filename)s - Line:%(lineno)d, %(levelname)s: %(message)s', level=level)
    logger = logging.getLogger(__name__)

    return logger
