"""Ứng dụng minh họa DA-10. Chạy từ thư mục gốc:  uvicorn app.main:app --reload"""
import sys
from contextlib import asynccontextmanager
from pathlib import Path

GOC = Path(__file__).resolve().parent.parent
if str(GOC) not in sys.path:
    sys.path.insert(0, str(GOC))

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.trang_thai import TRANG_THAI
from app.api import du_lieu, dung_lai, ket_qua, giam_chieu, du_doan, huan_luyen

THU_MUC_STATIC = Path(__file__).resolve().parent / "static"


@asynccontextmanager
async def vong_doi(_app):
    TRANG_THAI.nap()  # nạp dữ liệu một lần; huấn luyện đã làm ngoại tuyến
    yield


app = FastAPI(title="DA-10: Chữ số viết tay", lifespan=vong_doi)
app.include_router(du_lieu.router, prefix="/api")
app.include_router(dung_lai.router, prefix="/api")
app.include_router(ket_qua.router, prefix="/api")
app.include_router(giam_chieu.router, prefix="/api")
app.include_router(du_doan.router, prefix="/api")
app.include_router(huan_luyen.router, prefix="/api")
app.mount("/static", StaticFiles(directory=THU_MUC_STATIC), name="static")


@app.get("/")
def trang_chu():
    return FileResponse(THU_MUC_STATIC / "index.html")
