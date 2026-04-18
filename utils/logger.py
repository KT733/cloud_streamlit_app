import logging

def get_logger(name="app_logger"):
    """
    Creates and returns a logger with a specified name.
    
    The logger outputs logs to the console (stream) using a consistent format.
    If a logger with the same name already exists and has handlers, it won't duplicate them.

    Args:
        name (str): Name of the logger (default is "app_logger").

    Returns:
        logging.Logger: Configured logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # Prevent adding multiple handlers if the logger is reused
    if not logger.handlers:
        try:
            ch = logging.StreamHandler()
            formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
            ch.setFormatter(formatter)
            logger.addHandler(ch)
        except Exception as e:
            # Fallback to basicConfig if adding handler fails
            logging.basicConfig(level=logging.INFO)
            logger.error(f"Failed to attach custom stream handler: {e}")
    
    return logger