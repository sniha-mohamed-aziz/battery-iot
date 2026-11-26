"""Point d'entrée : `python run.py` (charge .env s'il existe)."""
import logging
import os

import uvicorn
from dotenv import load_dotenv

from app.main import create_app

load_dotenv()
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"),
                    format="%(asctime)s %(levelname)s %(name)s: %(message)s")
app = create_app()

if __name__ == "__main__":
    uvicorn.run(app, host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", "8000")))
