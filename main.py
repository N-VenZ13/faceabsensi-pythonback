from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from deepface import DeepFace
import os

app = FastAPI()

class VerifyRequest(BaseModel):
    image_path: str  # Path foto baru dari Laravel
    user_id: int

@app.post("/verify")
async def verify_face(req: VerifyRequest):
    try:
        # Kita asumsikan foto profil user sudah disimpan di folder 'database_wajah'
        # dengan nama file: 'user_1.jpg', 'user_2.jpg', dst
        db_path = "database_wajah" 
        target_path = req.image_path
        
        # DeepFace.verify membandingkan dua gambar
        # model_name="Facenet" atau "VGG-Face"
        result = DeepFace.verify(img1_path=target_path, 
                                 img2_path=f"{db_path}/user_{req.user_id}.jpg", 
                                 model_name="Facenet")
        
        return {"match": result["verified"], "distance": result["distance"]}
    
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

# Jalankan dengan: uvicorn main:app --reload --port 8001