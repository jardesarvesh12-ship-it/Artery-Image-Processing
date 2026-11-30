from fastapi import APIRouter, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from backend.services import CoronaryImageProcessor

router = APIRouter()

# Initialize a processor instance (no model path for now)
processor = CoronaryImageProcessor()

@router.post("/analyze-coronary", summary="Upload DICOM or image for AI analysis")
async def analyze_coronary_image(file: UploadFile = File(...)):
    try:
        file_bytes = await file.read()
        filename = file.filename or "unknown.dcm"
        result = processor.process_pipeline(file_bytes, filename)
        return JSONResponse(status_code=200, content=result)
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal processing error: {str(e)}")

@router.get("/health", summary="Service health check")
async def health_check():
    return {"status": "active", "service": "Cardiology Image Processing Backend"}
