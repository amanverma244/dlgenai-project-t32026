"""
SurfaceGuard - Industrial Surface Defect Segmentation Pipeline
"""
from .dataset import SurfaceDataset, decode, encode, create_stratified_split, CLASSES, C
from .models import ScratchUNet, build_segmentation_model
from .loss import MultiTaskDefectLoss
from .evaluate import compute_validation_metrics, filter_components, COMMON_METRICS
from .infer import predict_tta, generate_submission
