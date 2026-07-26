from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from deepface import DeepFace
import os

app = FastAPI()

class VerifyRequest(BaseModel):
    image_path: str
    user_id: int

@app.post("/verify")
async def verify_face(req: VerifyRequest):
    try:
        db_path = "database_wajah" 
        target_path = req.image_path
        reference_img = f"{db_path}/user_{req.user_id}.jpg"

        # 1. Pastikan foto referensi ada
        if not os.path.exists(reference_img):
            print(f"ERROR: Foto referensi {reference_img} tidak ditemukan!")
            return {"match": False, "distance": 99}

        print(f"Menganalisis: {target_path} vs {reference_img}")

        # 2. Gunakan Enforce_detection = False 
        # (Agar jika wajah agak miring/blur, aplikasi tidak langsung crash)
        result = DeepFace.verify(
            img1_path=target_path, 
            img2_path=reference_img, 
            model_name="Facenet",
            enforce_detection=False # SANGAT PENTING UNTUK TESTING!
        )
        
        # 3. Log Jarak (Distance)
        # Di Facenet, semakin kecil distance, semakin mirip. (Biasanya batasnya 0.40)
        distance = result["distance"]
        is_match = result["verified"]
        
        print(f"--- HASIL ---")
        print(f"Distance : {distance}")
        print(f"Verified : {is_match}")
        
        # 4. CUSTOM THRESHOLD (Toleransi Longgar)
        # Jika FaceNet bilang False, TAPI distance-nya di bawah 0.55, kita paksa True.
        # Ini berguna untuk mengatasi kualitas kamera HP yang buruk.
        if distance < 0.55: 
            is_match = True

        return {"match": is_match, "distance": distance}
    
    except Exception as e:
        print(f"AI ERROR: {str(e)}")
        raise HTTPException(status_code=400, detail=str(e))

# Jalankan dengan: uvicorn main:app --host 0.0.0.0 --port 8001