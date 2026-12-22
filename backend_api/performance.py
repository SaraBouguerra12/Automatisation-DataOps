from fastapi import APIRouter

from backend_api import storage


router = APIRouter()


@router.get("/monitoring/performance")
def get_performance():
    """Retourne les m?triques calcul?es sur les donn?es annot?es."""
    return storage.get_performance_metrics()
