from pydantic import BaseModel


CLASS_NAMES = [
    "Hardhat", "Mask", "NO-Hardhat", "NO-Mask",
    "NO-Safety Vest", "Person", "Safety Cone", "Safety Vest",
    "machinery", "vehicle",
]

VIOLATION_CLASSES = {"NO-Hardhat", "NO-Mask", "NO-Safety Vest"}


class Detection(BaseModel):
    class_id: int
    class_name: str
    score: float
    box_xyxy: list[float]
    is_violation: bool


class DetectResponse(BaseModel):
    detections: list[Detection]
    violation_count: int
    inference_ms: float
    model: str = "ppe_int8.onnx"
