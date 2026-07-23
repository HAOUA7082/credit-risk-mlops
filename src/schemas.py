"""Schémas Pydantic pour la validation des entrées/sorties de l'API."""

from typing import Literal

from pydantic import BaseModel, Field


class CreditApplication(BaseModel):
    person_age: int = Field(..., ge=18, le=100, description="Âge du demandeur")
    person_income: float = Field(..., gt=0, description="Revenu annuel")
    person_home_ownership: Literal["OWN", "MORTGAGE", "RENT", "OTHER"]
    person_emp_length: float = Field(..., ge=0, le=60, description="Ancienneté professionnelle (années)")
    loan_intent: Literal[
        "EDUCATION",
        "MEDICAL",
        "VENTURE",
        "PERSONAL",
        "HOMEIMPROVEMENT",
        "DEBTCONSOLIDATION",
    ]
    loan_grade: Literal["A", "B", "C", "D", "E", "F", "G"]
    loan_amnt: float = Field(..., gt=0, description="Montant du prêt demandé")
    loan_int_rate: float = Field(..., gt=0, description="Taux d'intérêt (%)")
    loan_percent_income: float = Field(..., ge=0, le=1, description="Part du revenu absorbée par le prêt")
    cb_person_default_on_file: Literal["Y", "N"]
    cb_person_cred_hist_length: int = Field(..., ge=0, description="Ancienneté de l'historique de crédit (années)")

    class Config:
        json_schema_extra = {
            "example": {
                "person_age": 27,
                "person_income": 55000,
                "person_home_ownership": "RENT",
                "person_emp_length": 4.0,
                "loan_intent": "EDUCATION",
                "loan_grade": "B",
                "loan_amnt": 8000,
                "loan_int_rate": 11.5,
                "loan_percent_income": 0.15,
                "cb_person_default_on_file": "N",
                "cb_person_cred_hist_length": 5,
            }
        }


class PredictionResponse(BaseModel):
    loan_status: int = Field(..., description="0 = pas de défaut prévu, 1 = défaut prévu")
    default_probability: float = Field(..., description="Probabilité de défaut (classe 1)")
    risk_level: Literal["faible", "modéré", "élevé"]
