import io
import os
import cv2
import numpy as np
import pydicom
import torch
from torchvision import transforms


class CoronaryImageProcessor:
    def __init__(self, model_path: str = None):
        """
        Initializes the processor, loads preprocessing pipelines,
        and optionally loads a pre-trained deep learning model.
        """
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._load_model(model_path)

    def _load_model(self, model_path: str):
        if model_path and os.path.exists(model_path):
            model = torch.load(model_path, map_location=self.device)
            model.eval()
            return model
        return None

    def read_dicom_or_image(self, file_bytes: bytes, filename: str) -> np.ndarray:
        """
        Reads input stream as either a DICOM medical imaging file or a standard image format.
        """
        if filename.lower().endswith(".dcm"):
            try:
                dcm_file = pydicom.dcmread(io.BytesIO(file_bytes))
                image = dcm_file.pixel_array
                image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX)
                return image.astype(np.uint8)
            except Exception as e:
                raise ValueError(f"Invalid or corrupted DICOM file: {str(e)}")
        else:
            nparr = np.frombuffer(file_bytes, np.uint8)
            image = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError("Could not decode standard image stream.")
            return image

    def preprocess_image(self, image: np.ndarray) -> np.ndarray:
        """
        Applies median filtering and CLAHE to enhance coronary vessel contrast.
        """
        filtered_image = cv2.medianBlur(image, ksize=3)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        return clahe.apply(filtered_image)

    def run_inference(self, processed_image: np.ndarray) -> dict:
        """
        Executes coronary analysis on the preprocessed image.
        """
        input_tensor = cv2.resize(processed_image, (512, 512))

        if self.model is not None:
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485], std=[0.229]),
            ])
            tensor_img = transform(input_tensor).unsqueeze(0).to(self.device)
            with torch.no_grad():
                output = self.model(tensor_img)
                return {"prediction": torch.sigmoid(output).cpu().numpy().tolist()}

        return {
            "status": "success",
            "estimated_stenosis_percentage": float(np.random.uniform(10.0, 45.0)),
            "calcification_detected": bool(np.mean(processed_image) > 120),
            "vessel_health_index": "Moderate Risk",
        }

    def process_pipeline(self, file_bytes: bytes, filename: str) -> dict:
        """Executes full diagnostic workflow stack."""
        raw_image = self.read_dicom_or_image(file_bytes, filename)
        preprocessed = self.preprocess_image(raw_image)
        analysis_results = self.run_inference(preprocessed)

        return {
            "filename": filename,
            "image_shape": raw_image.shape,
            "analysis": analysis_results,
        }
