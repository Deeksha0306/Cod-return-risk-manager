from datetime import datetime
from typing import Literal, Optional
from pydantic import BaseModel, Field

Category = Literal["Fashion", "Footwear", "Electronics", "Beauty", "Home", "Grocery", "Accessories"]
DeviceType = Literal["Mobile", "Desktop"]
PincodeTier = Literal["Metro", "Tier2", "Tier3", "Rural"]


class ScoreRequest(BaseModel):
    order_id: Optional[int] = Field(None, description="Optional caller-supplied reference ID for audit/logging")
    customer_id: str = Field(..., description="Customer identifier — used to look up point-in-time order history")
    delivery_pincode: str = Field(..., description="Delivery pincode — used to look up point-in-time RTO history")
    pincode_tier: PincodeTier = Field(..., description="Pincode tier — required since it can't be inferred for a never-before-seen pincode")
    category: Category
    device_type: DeviceType
    order_value: float = Field(..., gt=0, description="Order value in INR")
    discount_percent: float = Field(..., ge=0, le=70)
    item_count: int = Field(..., ge=1, le=10)
    coupon_used: bool
    order_timestamp: Optional[datetime] = Field(
        None, description="Order placement time; defaults to server time if omitted. "
                           "hour_of_day/day_of_week are derived from this, not caller-supplied."
    )

    class Config:
        json_schema_extra = {
            "example": {
                "customer_id": "CUST01393",
                "delivery_pincode": "PIN0377",
                "pincode_tier": "Metro",
                "category": "Fashion",
                "device_type": "Mobile",
                "order_value": 543.16,
                "discount_percent": 13.3,
                "item_count": 1,
                "coupon_used": True,
                "order_timestamp": "2025-05-09T21:26:59",
            }
        }


class ThresholdsOut(BaseModel):
    approve_flag: float
    flag_block: float


class ExpectedCostOut(BaseModel):
    APPROVE: float
    FLAG: float
    BLOCK: float


class ReasonsOut(BaseModel):
    risk_increasing_factors: list[str]
    risk_decreasing_factors: list[str]


class ComputedFeaturesOut(BaseModel):
    """Transparency: exactly what the server computed and fed to the model — useful for
    debugging and is exactly what Phase 8's audit log will persist."""
    is_first_order: int
    customer_matured_orders_count: int
    customer_past_return_rate: Optional[float]
    pincode_matured_orders_count: int
    pincode_hist_rto_rate: float
    pincode_rate_is_estimated: int
    hour_of_day: int
    day_of_week: int


class ScoreResponse(BaseModel):
    order_id: Optional[int]
    risk_score: float
    decision: Literal["APPROVE", "FLAG", "BLOCK"]
    thresholds: ThresholdsOut
    expected_cost: ExpectedCostOut
    reasons: ReasonsOut
    computed_features: ComputedFeaturesOut
    model_version: str
    policy_version: str


class ScenarioRequest(BaseModel):
    scenario_name: str
    overrides: dict[str, float] = Field(
        ..., description="Any subset of: FIXED_LOGISTICS_COST_RTO, DAMAGE_RATE, MARGIN_RATE, "
                          "BLOCK_RECOVERY_RATE, REVIEW_COST, REVIEW_EFFECTIVENESS, REVIEW_CAPACITY_FRACTION"
    )