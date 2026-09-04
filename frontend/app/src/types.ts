// Type definitions for CORDON Risk Console data shapes.
// These describe the REAL data structures embedded from Phases 1-11's
// actual outputs — not speculative API contracts.

export type Decision = "APPROVE" | "FLAG" | "BLOCK";

export interface ExpectedCost {
  APPROVE: number;
  FLAG: number;
  BLOCK: number;
}

export interface CustomerHistoryEntry {
  id: number;
  date: string;
  category: string;
  value: number;
  returned: boolean;
}

export interface PincodeHistoryEntry {
  id: number;
  date: string;
  category: string;
  returned: boolean;
}

export interface CustomerHistory {
  totalMatured: number;
  returnRate: number;
  recent: CustomerHistoryEntry[];
}

export interface PincodeHistory {
  totalMatured: number;
  rtoRate: number;
  tier: string;
  recent: PincodeHistoryEntry[];
}

export interface Order {
  id: number;
  decision: Decision;
  risk: number;
  category: string;
  orderValue: number | null;
  tier: string | null;
  customer: string;
  pincode: string;
  device: string;
  discount: number;
  items: number;
  isFirstOrder: boolean;
  up: string[];
  down: string[];
  expectedCost: ExpectedCost;
  customerHistory?: CustomerHistory;
  pincodeHistory?: PincodeHistory;
}

export interface BaselinePolicy {
  name: string;
  cost: number;
  isOurs?: boolean;
}

export interface TornadoRow {
  name: string;
  low: number;
  high: number;
}

export interface ShapFeature {
  feature: string;
  value: number;
}

export interface CategoryShap {
  category: string;
  value: number;
}

export interface MonitoringAlert {
  severity: "HIGH" | "MEDIUM";
  check: string;
  detail: string;
}

export interface AuditRecord {
  id: number;
  eventId: string;
  eventType: "SCORE_DECISION" | "AGENT_INVOCATION";
  timestamp: string;
  orderId: number | null;
  modelVersion: string | null;
  policyVersion: string | null;
  payloadJson: string;
  prevHash: string;
  recordHash: string;
}

export interface WalkForwardFold {
  fold: number;
  rocAuc: number;
  period: string;
}

export interface CostAssumptions {
  FIXED_LOGISTICS_COST_RTO: number;
  DAMAGE_RATE: number;
  MARGIN_RATE: number;
  BLOCK_RECOVERY_RATE: number;
  REVIEW_COST: number;
  REVIEW_EFFECTIVENESS: number;
  REVIEW_CAPACITY_FRACTION: number;
}

export interface DecisionBucket {
  count: number;
  rtoRate: number;
}

// ---- Live Score screen (real API call, not embedded data) ----
export interface LiveScoreRequest {
  customer_id: string;
  delivery_pincode: string;
  pincode_tier: string;
  category: string;
  device_type: string;
  order_value: number;
  discount_percent: number;
  item_count: number;
  coupon_used: boolean;
  order_timestamp: string;
}

export interface LiveScoreResponse {
  order_id: number | null;
  risk_score: number;
  decision: Decision;
  thresholds: { approve_flag: number; flag_block: number };
  expected_cost: { APPROVE: number; FLAG: number; BLOCK: number };
  reasons: { risk_increasing_factors: string[]; risk_decreasing_factors: string[] };
  computed_features: Record<string, unknown>;
  model_version: string;
  policy_version: string;
}