from datetime import datetime

from sqlalchemy import Column, Float, Integer, String, DateTime

from app.database.database import Base


class Prediction(Base):
    __tablename__ = "predictions"

    id                   = Column(Integer, primary_key=True, index=True)
    filename             = Column(String(255), nullable=False)
    fertilizer_type      = Column(String(50), nullable=False)
    confidence           = Column(Float, nullable=False)
    original_image_path  = Column(String(255), nullable=True)
    annotated_image_path = Column(String(255), nullable=True)
    processing_time_ms   = Column(Float, nullable=True)
    prediction_date      = Column(DateTime, default=datetime.utcnow)
    status               = Column(String(20), default="success")
