from datetime import date

from sqlalchemy import Boolean, Date, Float, ForeignKey, String
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class Company(Base):
    __tablename__ = "companies"

    corp_code: Mapped[str] = mapped_column(String(8), primary_key=True)
    corp_name: Mapped[str] = mapped_column(String(200), index=True)
    stock_code: Mapped[str | None] = mapped_column(String(6))


class ContractRecord(Base):
    __tablename__ = "contracts"

    rcept_no: Mapped[str] = mapped_column(String(14), primary_key=True)
    rcept_dt: Mapped[date] = mapped_column(Date, index=True)
    supplier_corp_code: Mapped[str] = mapped_column(ForeignKey("companies.corp_code"), index=True)
    customer_name_raw: Mapped[str] = mapped_column(String(300))
    customer_corp_code: Mapped[str | None] = mapped_column(
        ForeignKey("companies.corp_code"), index=True
    )
    contract_title: Mapped[str | None] = mapped_column(String(500))
    amount_krw: Mapped[float | None] = mapped_column(Float)
    revenue_ratio_pct: Mapped[float | None] = mapped_column(Float)
    start_date: Mapped[date | None] = mapped_column(Date)
    end_date: Mapped[date | None] = mapped_column(Date)
    is_correction: Mapped[bool] = mapped_column(Boolean, default=False)
