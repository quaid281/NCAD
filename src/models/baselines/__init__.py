"""Modern Deep Learning Baselines for Time-Series Anomaly Detection (2022-2025).

Includes:
- Anomaly Transformer (ICLR 2022)
- TimesNet (ICLR 2023)
- DCdetector (KDD 2023)
- TranAD (VLDB 2022)
- CATCH (ICLR 2025)
"""

from src.models.baselines.anomaly_transformer import AnomalyTransformer
from src.models.baselines.catch import CATCH
from src.models.baselines.dcdetector import DCdetector
from src.models.baselines.timesnet import TimesNet
from src.models.baselines.tranad import TranAD

__all__ = [
    "AnomalyTransformer",
    "CATCH",
    "DCdetector",
    "TimesNet",
    "TranAD",
]
