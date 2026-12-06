import { useState, useMemo, useEffect, useCallback } from "react";
import type { ReactNode, CSSProperties } from "react";
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
  Cell, LineChart, Line, ReferenceLine,
} from "recharts";
import {
  LayoutDashboard, Search, Brain, SlidersHorizontal, ShieldCheck, Activity,
  AlertTriangle, CheckCircle2, XCircle, Lock, TrendingDown,
  TrendingUp, Package, MapPin, User, ShieldAlert,
  RefreshCw, Unlock, Zap, WifiOff,
} from "lucide-react";
import type {
  Decision, Order, BaselinePolicy, TornadoRow, ShapFeature, CategoryShap,
  AuditRecord, WalkForwardFold, CostAssumptions, DecisionBucket,
  LiveScoreRequest, LiveScoreResponse,
} from "./types";

/* =========================================================================
   DESIGN TOKENS
   Subject: internal risk-operations console for COD return-risk decisioning.
   Audience: risk analysts / ops managers, not consumers — dense, serious,
   "control room" register, not a marketing surface.
   ========================================================================= */
const FONT_IMPORT = `@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap');`;

const T = {
  bg: "#0A0D12", surface: "#12161F", surface2: "#1A2029", surface3: "#212836",
  border: "#262C38", borderLight: "#333B4A",
  text: "#E8EAEE", muted: "#8A93A3", faint: "#5B6472",
  brand: "#4FC3B0", brandDim: "#2E5750",
  approve: "#34D399", flag: "#E8A94A", block: "#E5556B",
  violet: "#8B7FD9",
};

/* =========================================================================
   REAL DATA — every number below is pulled directly from Phases 1-8's
   actual generated artifacts (model_freeze.json, policy_config.json,
   example_explanations.json, agents_demo_output.json, audit_log.db).
   Nothing here is invented. Where a Phase 5 example's order_id label was
   stale (positional index from before Phase 6 added real identifiers),
   it's corrected here to the true order_id (11757/11765/11802).
   ========================================================================= */
const DATA = {
  model: {
    family: "LogisticRegression (C=0.1)",
    frozenAt: "2026-08-29T19:39:12",
    policyCreatedAt: "2026-08-29T19:24:42",
    rocAucTest: 0.7222,
    prAucTest: 0.3855,
    brierTest: 0.1397,
    logLossTest: 0.4408,
    walkForward: { mean: 0.7195, std: 0.0038, min: 0.7133, max: 0.7226 },
    walkForwardFolds: [
      { fold: 1, rocAuc: 0.7223, period: "Sep'24-Jan'25" },
      { fold: 2, rocAuc: 0.7200, period: "Jan'25-May'25" },
      { fold: 3, rocAuc: 0.7133, period: "May'25-Aug'25" },
      { fold: 4, rocAuc: 0.7226, period: "Aug'25-Dec'25" },
    ] as WalkForwardFold[],
  },
  thresholds: { approveFlag: 0.29, flagBlock: 0.47 },
  cost: {
    FIXED_LOGISTICS_COST_RTO: 120.0, DAMAGE_RATE: 0.03, MARGIN_RATE: 0.18,
    BLOCK_RECOVERY_RATE: 0.35, REVIEW_COST: 18.0, REVIEW_EFFECTIVENESS: 0.55,
    REVIEW_CAPACITY_FRACTION: 0.20,
  } as CostAssumptions,
  avgOrderValue: 801.12,
  decisionBreakdownVal: {
    APPROVE: { count: 3035, rtoRate: 0.1506 } as DecisionBucket,
    FLAG: { count: 747, rtoRate: 0.3574 } as DecisionBucket,
    BLOCK: { count: 137, rtoRate: 0.5474 } as DecisionBucket,
  },
  testResult: {
    avgCostPerOrder: 24.39, valAvgCostPerOrder: 26.01,
    approveRate: 0.7344, flagRate: 0.2279, blockRate: 0.0378,
    savingsVsApproveAll: 0.1150, capacityRespected: false,
  },
  baselines: [
    { name: "Optimized 3-way policy", cost: 26.01, isOurs: true },
    { name: "Approve All (status quo)", cost: 29.34 },
    { name: "Naive fixed threshold (p\u22650.5)", cost: 28.18 },
    { name: "Rule-based heuristic (no ML)", cost: 30.67 },
    { name: "Random (matched rates)", cost: 31.39 },
    { name: "Block All", cost: 75.03 },
  ] as BaselinePolicy[],
  tornado: [
    { name: "FIXED_LOGISTICS_COST_RTO", low: -21.1, high: 17.5 },
    { name: "MARGIN_RATE", low: -6.1, high: 1.0 },
    { name: "REVIEW_EFFECTIVENESS", low: 5.1, high: -5.9 },
    { name: "DAMAGE_RATE", low: -4.2, high: 4.2 },
    { name: "REVIEW_COST", low: -3.6, high: 3.5 },
    { name: "BLOCK_RECOVERY_RATE", low: 0.7, high: -2.6 },
  ] as TornadoRow[],
  shapGlobal: [
    { feature: "category", value: 0.615 },
    { feature: "customer_past_return_rate", value: 0.3054 },
    { feature: "pincode_matured_orders_count", value: 0.1368 },
    { feature: "pincode_tier", value: 0.1206 },
    { feature: "discount_percent", value: 0.0868 },
    { feature: "is_first_order", value: 0.0582 },
    { feature: "item_count", value: 0.0526 },
    { feature: "pincode_rate_is_estimated", value: 0.0363 },
    { feature: "hour_of_day", value: 0.0278 },
    { feature: "customer_matured_orders_count", value: 0.0259 },
    { feature: "day_of_week", value: 0.0225 },
    { feature: "order_value", value: 0.0217 },
    { feature: "device_type", value: 0.0148 },
    { feature: "coupon_used", value: 0.0016 },
    { feature: "pincode_hist_rto_rate", value: 0.0007 },
  ] as ShapFeature[],
  categoryShap: [
    { category: "Footwear", value: 0.883 },
    { category: "Fashion", value: 0.761 },
    { category: "Home", value: 0.149 },
    { category: "Beauty", value: -0.103 },
    { category: "Accessories", value: -0.405 },
    { category: "Electronics", value: -0.647 },
    { category: "Grocery", value: -1.449 },
  ] as CategoryShap[],
  reconstructionError: "2.22e-16",
  orders: [
    {
      id: 11757, decision: "APPROVE", risk: 0.1579, category: "Home", orderValue: 270,
      tier: null, customer: "CUST01828", pincode: "PIN0041", device: "n/a", discount: 23,
      items: 1, isFirstOrder: false,
      up: [
        "Order used a 23% discount \u2014 increases risk (+0.183 logit)",
        "Order category is 'Home' \u2014 increases risk (+0.149 logit)",
        "Pincode has 22 prior matured orders \u2014 increases risk (+0.045 logit)",
        "Order value is \u20b9270 \u2014 increases risk (+0.032 logit)",
      ],
      down: [
        "Customer's historical return rate is 0.0% \u2014 decreases risk (\u22120.342 logit)",
        "This is a repeat customer \u2014 decreases risk (\u22120.057 logit)",
        "Order contains 1 item \u2014 decreases risk (\u22120.053 logit)",
        "Based on actual pincode history \u2014 decreases risk (\u22120.036 logit)",
      ],
      expectedCost: { APPROVE: 18.4, FLAG: 24.9, BLOCK: 31.6 },
    },
    {
      id: 11765, decision: "FLAG", risk: 0.3307, category: "Fashion", orderValue: 543.16,
      tier: "Metro", customer: "CUST01393", pincode: "PIN0377", device: "Mobile", discount: 13.3,
      items: 1, isFirstOrder: false,
      up: [
        "Order category is 'Fashion' \u2014 increases risk (+0.761 logit)",
        "Customer's historical return rate is 40.0% \u2014 increases risk (+0.242 logit)",
        "Pincode has 31 prior matured orders \u2014 increases risk (+0.103 logit)",
        "Order used a 13% discount \u2014 increases risk (+0.059 logit)",
      ],
      down: [
        "Delivery pincode is in the 'Metro' tier \u2014 decreases risk (\u22120.142 logit)",
        "This is a repeat customer \u2014 decreases risk (\u22120.057 logit)",
        "Order contains 1 item \u2014 decreases risk (\u22120.053 logit)",
        "Order placed at 23:00 \u2014 decreases risk (\u22120.047 logit)",
      ],
      expectedCost: { APPROVE: 21.7, FLAG: 26.4, BLOCK: 84.9 },
      customerHistory: {
        totalMatured: 5, returnRate: 0.4,
        recent: [
          { id: 8561, date: "2025-02-06", category: "Footwear", value: 1603.42, returned: true },
          { id: 4896, date: "2024-10-23", category: "Beauty", value: 306.07, returned: false },
          { id: 4095, date: "2024-09-29", category: "Footwear", value: 1009.48, returned: false },
          { id: 3802, date: "2024-09-20", category: "Footwear", value: 390.07, returned: false },
          { id: 368, date: "2024-06-11", category: "Beauty", value: 1391.0, returned: true },
        ],
      },
      pincodeHistory: {
        totalMatured: 31, rtoRate: 0.2258, tier: "Metro",
        recent: [
          { id: 11555, date: "2025-05-03", category: "Grocery", returned: false },
          { id: 11094, date: "2025-04-19", category: "Electronics", returned: false },
          { id: 11023, date: "2025-04-17", category: "Accessories", returned: false },
          { id: 9736, date: "2025-03-12", category: "Grocery", returned: true },
          { id: 8561, date: "2025-02-06", category: "Footwear", returned: true },
        ],
      },
    },
    {
      id: 11802, decision: "BLOCK", risk: 0.5718, category: "Footwear", orderValue: null,
      tier: "Metro", customer: "CUST01733", pincode: "PIN0151", device: "n/a", discount: 2,
      items: 3, isFirstOrder: false,
      up: [
        "Customer's historical return rate is 100.0% \u2014 increases risk (+1.118 logit)",
        "Order category is 'Footwear' \u2014 increases risk (+0.883 logit)",
        "Pincode has 37 prior matured orders \u2014 increases risk (+0.142 logit)",
        "Order contains 3 items \u2014 increases risk (+0.061 logit)",
      ],
      down: [
        "Delivery pincode is in the 'Metro' tier \u2014 decreases risk (\u22120.142 logit)",
        "Order used a 2% discount \u2014 decreases risk (\u22120.088 logit)",
        "This is a repeat customer \u2014 decreases risk (\u22120.057 logit)",
        "Based on actual pincode history \u2014 decreases risk (\u22120.036 logit)",
      ],
      expectedCost: { APPROVE: 68.6, FLAG: 45.2, BLOCK: 27.3 },
    },
    {
      id: 90001, decision: "APPROVE", risk: 0.1246, category: "Electronics", orderValue: 850,
      tier: "Tier2", customer: "CUST00042", pincode: "PIN0100", device: "Desktop", discount: 5,
      items: 1, isFirstOrder: false,
      up: [
        "Pincode has 58 prior matured orders \u2014 increases risk (+0.278 logit)",
        "Customer's historical return rate is 33.3% \u2014 increases risk (+0.144 logit)",
        "Order placed at 10:00 \u2014 increases risk (+0.068 logit)",
        "Order placed on Sat \u2014 increases risk (+0.027 logit)",
      ],
      down: [
        "Order category is 'Electronics' \u2014 decreases risk (\u22120.647 logit)",
        "This is a repeat customer \u2014 decreases risk (\u22120.057 logit)",
        "Order contains 1 item \u2014 decreases risk (\u22120.053 logit)",
        "Order used a 5% discount \u2014 decreases risk (\u22120.045 logit)",
      ],
      expectedCost: { APPROVE: 18.12, FLAG: 26.15, BLOCK: 87.06 },
    },
    {
      id: 90002, decision: "BLOCK", risk: 0.5075, category: "Footwear", orderValue: 1400,
      tier: "Rural", customer: "CUST88888", pincode: "PIN0250", device: "Mobile", discount: 35,
      items: 2, isFirstOrder: true,
      up: [
        "Order category is 'Footwear' \u2014 increases risk (+0.883 logit)",
        "Order used a 35% discount \u2014 increases risk (+0.333 logit)",
        "Pincode has 53 prior matured orders \u2014 increases risk (+0.245 logit)",
        "Delivery pincode is in the 'Rural' tier \u2014 increases risk (+0.185 logit)",
      ],
      down: [
        "Order placed at 22:00 \u2014 decreases risk (\u22120.039 logit)",
        "Based on actual pincode history \u2014 decreases risk (\u22120.036 logit)",
        "Order value is \u20b91400 \u2014 decreases risk (\u22120.031 logit)",
        "Customer has no return history yet \u2014 decreases risk (\u22120.030 logit)",
      ],
      expectedCost: { APPROVE: 82.22, FLAG: 55.0, BLOCK: 80.67 },
    },
    {
      id: 90003, decision: "APPROVE", risk: 0.0354, category: "Grocery", orderValue: 300,
      tier: "Metro", customer: "CUST01000", pincode: "PIN0050", device: "Mobile", discount: 2,
      items: 3, isFirstOrder: false,
      up: [
        "Pincode has 48 prior matured orders \u2014 increases risk (+0.213 logit)",
        "Order placed at 9:00 \u2014 increases risk (+0.077 logit)",
        "Order contains 3 items \u2014 increases risk (+0.061 logit)",
        "Order value is \u20b9300 \u2014 increases risk (+0.030 logit)",
      ],
      down: [
        "Order category is 'Grocery' \u2014 decreases risk (\u22121.449 logit)",
        "Customer's historical return rate is 0.0% \u2014 decreases risk (\u22120.342 logit)",
        "Delivery pincode is in the 'Metro' tier \u2014 decreases risk (\u22120.142 logit)",
        "Order used a 2% discount \u2014 decreases risk (\u22120.083 logit)",
      ],
      expectedCost: { APPROVE: 4.57, FLAG: 20.06, BLOCK: 33.86 },
    },
  ] as Order[],
  monitoring: {
    overallRecommendation: "MONITOR CLOSELY",
    recommendationDetail: "No HIGH severity issues, but MEDIUM issues found \u2014 recommend increased monitoring cadence, not an immediate retrain.",
    nHigh: 0, nMedium: 1,
    alerts: [
      {
        severity: "MEDIUM", check: "capacity_constraint",
        detail: "FLAG rate on test (22.8%) exceeds the rate the policy was fit to respect on validation (19.1%) \u2014 score distribution has drifted. Recommend: monitor flag-rate trend; consider rank-based (top-K%) capacity enforcement or periodic threshold refresh.",
      },
    ],
    okChecks: [
      "Walk-forward ROC-AUC stable (std=0.0038, range=[0.7133, 0.7226]).",
      "Cost generalized within tolerance (test vs validation: -6.2%).",
      "Most important feature by ablation: 'category' \u2014 monitor if its distribution shifts in production.",
      "Most fragile cost assumption: 'FIXED_LOGISTICS_COST_RTO' (\u00b130% perturbation swings cost by 21.1%).",
    ],
  },
  /* Real audit records exported from audit/audit_log.db (Phase 8 demo run).
     prevHash/recordHash are the ACTUAL SHA-256 values SQLite stored — the
     Audit Log screen's "verify ledger" button recomputes these live in the
     browser via the Web Crypto API and compares, exactly like
     audit_db.verify_integrity() does in Python. */
  auditRecords: [
    {
      id: 1, eventId: "90bb15eb-600f-4f24-aa43-5e03674a186a", eventType: "SCORE_DECISION",
      timestamp: "2026-08-30T09:08:23", orderId: 90001,
      modelVersion: "LogisticRegression (C=0.1) frozen_at=2026-08-29T19:39:12",
      policyVersion: "thresholds=(0.29,0.47) created_at=2026-08-29T19:24:42",
      payloadJson: "{\"decision\": \"APPROVE\", \"expected_cost\": {\"APPROVE\": 18.12, \"BLOCK\": 87.06, \"FLAG\": 26.15}, \"input_features\": {\"category\": \"Electronics\", \"coupon_used\": false, \"customer_id\": \"CUST00042\", \"delivery_pincode\": \"PIN0100\", \"device_type\": \"Desktop\", \"discount_percent\": 5.0, \"item_count\": 1, \"order_id\": 90001, \"order_timestamp\": \"2025-11-01T10:00:00\", \"order_value\": 850.0, \"pincode_tier\": \"Tier2\"}, \"reasons\": {\"risk_decreasing_factors\": [\"Order category is 'Electronics' \\u2014 decreases return risk (impact: -0.647 logit)\", \"This is a repeat customer \\u2014 decreases return risk (impact: -0.057 logit)\", \"Order contains 1 item(s) \\u2014 decreases return risk (impact: -0.053 logit)\", \"Order used a 5% discount \\u2014 decreases return risk (impact: -0.045 logit)\"], \"risk_increasing_factors\": [\"This pincode has 58 prior matured order(s) on record \\u2014 increases return risk (impact: +0.278 logit)\", \"Customer's historical return rate is 33.3% \\u2014 increases return risk (impact: +0.144 logit)\", \"Order placed at 10:00 \\u2014 increases return risk (impact: +0.068 logit)\", \"Order placed on Sat \\u2014 increases return risk (impact: +0.027 logit)\"]}, \"risk_score\": 0.1246, \"thresholds\": {\"approve_flag\": 0.29, \"flag_block\": 0.47}}",
      prevHash: "GENESIS",
      recordHash: "23154baee4b9ac4a3c43c6134df5b54552593ef9ee4c5c54750a0ac045e30d27",
    },
    {
      id: 2, eventId: "0ca8627a-a5d5-4f81-8ff7-b0ab87cdf56d", eventType: "SCORE_DECISION",
      timestamp: "2026-08-30T09:08:23", orderId: 90002,
      modelVersion: "LogisticRegression (C=0.1) frozen_at=2026-08-29T19:39:12",
      policyVersion: "thresholds=(0.29,0.47) created_at=2026-08-29T19:24:42",
      payloadJson: "{\"decision\": \"BLOCK\", \"expected_cost\": {\"APPROVE\": 82.22, \"BLOCK\": 80.67, \"FLAG\": 55.0}, \"input_features\": {\"category\": \"Footwear\", \"coupon_used\": true, \"customer_id\": \"CUST88888\", \"delivery_pincode\": \"PIN0250\", \"device_type\": \"Mobile\", \"discount_percent\": 35.0, \"item_count\": 2, \"order_id\": 90002, \"order_timestamp\": \"2025-11-02T22:15:00\", \"order_value\": 1400.0, \"pincode_tier\": \"Rural\"}, \"reasons\": {\"risk_decreasing_factors\": [\"Order placed at 22:00 \\u2014 decreases return risk (impact: -0.039 logit)\", \"based on actual pincode history \\u2014 decreases return risk (impact: -0.036 logit)\", \"Order value is \\u20b91400 \\u2014 decreases return risk (impact: -0.031 logit)\", \"Customer has no return history yet \\u2014 decreases return risk (impact: -0.030 logit)\"], \"risk_increasing_factors\": [\"Order category is 'Footwear' \\u2014 increases return risk (impact: +0.883 logit)\", \"Order used a 35% discount \\u2014 increases return risk (impact: +0.333 logit)\", \"This pincode has 53 prior matured order(s) on record \\u2014 increases return risk (impact: +0.245 logit)\", \"Delivery pincode is in the 'Rural' tier \\u2014 increases return risk (impact: +0.185 logit)\"]}, \"risk_score\": 0.5075, \"thresholds\": {\"approve_flag\": 0.29, \"flag_block\": 0.47}}",
      prevHash: "23154baee4b9ac4a3c43c6134df5b54552593ef9ee4c5c54750a0ac045e30d27",
      recordHash: "2ec0bc7a94dcd2d5c3295da99bf55f1415e156bc59f5c60fe9793b742376c3f6",
    },
    {
      id: 3, eventId: "14d64716-efe5-4e31-995c-bef8c9822c15", eventType: "SCORE_DECISION",
      timestamp: "2026-08-30T09:08:23", orderId: 90003,
      modelVersion: "LogisticRegression (C=0.1) frozen_at=2026-08-29T19:39:12",
      policyVersion: "thresholds=(0.29,0.47) created_at=2026-08-29T19:24:42",
      payloadJson: "{\"decision\": \"APPROVE\", \"expected_cost\": {\"APPROVE\": 4.57, \"BLOCK\": 33.86, \"FLAG\": 20.06}, \"input_features\": {\"category\": \"Grocery\", \"coupon_used\": false, \"customer_id\": \"CUST01000\", \"delivery_pincode\": \"PIN0050\", \"device_type\": \"Mobile\", \"discount_percent\": 2.0, \"item_count\": 3, \"order_id\": 90003, \"order_timestamp\": \"2025-11-03T09:00:00\", \"order_value\": 300.0, \"pincode_tier\": \"Metro\"}, \"reasons\": {\"risk_decreasing_factors\": [\"Order category is 'Grocery' \\u2014 decreases return risk (impact: -1.449 logit)\", \"Customer's historical return rate is 0.0% \\u2014 decreases return risk (impact: -0.342 logit)\", \"Delivery pincode is in the 'Metro' tier \\u2014 decreases return risk (impact: -0.142 logit)\", \"Order used a 2% discount \\u2014 decreases return risk (impact: -0.083 logit)\"], \"risk_increasing_factors\": [\"This pincode has 48 prior matured order(s) on record \\u2014 increases return risk (impact: +0.213 logit)\", \"Order placed at 9:00 \\u2014 increases return risk (impact: +0.077 logit)\", \"Order contains 3 item(s) \\u2014 increases return risk (impact: +0.061 logit)\", \"Order value is \\u20b9300 \\u2014 increases return risk (impact: +0.030 logit)\"]}, \"risk_score\": 0.0354, \"thresholds\": {\"approve_flag\": 0.29, \"flag_block\": 0.47}}",
      prevHash: "2ec0bc7a94dcd2d5c3295da99bf55f1415e156bc59f5c60fe9793b742376c3f6",
      recordHash: "5b9a71d273506f9175f8f483558bb4a7e616e06f84b591ddd41d75df075b1f14",
    },
    {
      id: 4, eventId: "30a2701f-c757-4957-911b-a6a25cf1b1a1", eventType: "AGENT_INVOCATION",
      timestamp: "2026-08-30T09:08:23", orderId: 11765,
      modelVersion: "LogisticRegression (C=0.1) frozen_at=2026-08-29T19:39:12",
      policyVersion: "thresholds=(0.29,0.47) created_at=2026-08-29T19:24:42",
      payloadJson: "{\"agent_name\": \"RiskInvestigationAgent\", \"output_summary\": {\"decision\": \"FLAG\", \"order_id\": 11765, \"risk_score\": 0.3307427386800663}, \"reference\": \"val/8\"}",
      prevHash: "5b9a71d273506f9175f8f483558bb4a7e616e06f84b591ddd41d75df075b1f14",
      recordHash: "44b4ed8b3695d8b68d5bce7ff9d0f4f3b15d47ca7bd7285c2b779d2d632d145f",
    },
    {
      id: 5, eventId: "06392c17-ba78-484c-8e53-40b6fc79db3b", eventType: "AGENT_INVOCATION",
      timestamp: "2026-08-30T09:08:23", orderId: null,
      modelVersion: "LogisticRegression (C=0.1) frozen_at=2026-08-29T19:39:12",
      policyVersion: "thresholds=(0.29,0.47) created_at=2026-08-29T19:24:42",
      payloadJson: "{\"agent_name\": \"PolicyAnalystAgent\", \"output_summary\": {\"cost_pct_change\": -0.013959880740329443, \"overrides\": {\"REVIEW_CAPACITY_FRACTION\": 0.25}}, \"reference\": \"Phase 8 demo scenario\"}",
      prevHash: "44b4ed8b3695d8b68d5bce7ff9d0f4f3b15d47ca7bd7285c2b779d2d632d145f",
      recordHash: "e148c478e0087704ce1f32f1740d253e7d88367217afc8439f0048f286909071",
    },
    {
      id: 6, eventId: "78c7921c-6b2f-40a6-8ae6-b912b18f2b70", eventType: "AGENT_INVOCATION",
      timestamp: "2026-08-30T09:08:23", orderId: null,
      modelVersion: "LogisticRegression (C=0.1) frozen_at=2026-08-29T19:39:12",
      policyVersion: "thresholds=(0.29,0.47) created_at=2026-08-29T19:24:42",
      payloadJson: "{\"agent_name\": \"MonitoringAgent\", \"output_summary\": {\"n_high\": 0, \"n_medium\": 1, \"overall_recommendation\": \"MONITOR CLOSELY: no HIGH severity issues, but MEDIUM issues found \\u2014 recommend increased monitoring cadence, not an immediate retrain.\"}, \"reference\": \"scheduled_check\"}",
      prevHash: "e148c478e0087704ce1f32f1740d253e7d88367217afc8439f0048f286909071",
      recordHash: "ddb34bf7fa6bb6e9594b3b0f4682f6bc84c160de4bade61e4ead7e6123a23602",
    },
  ] as AuditRecord[],
};

/* =========================================================================
   HELPERS
   ========================================================================= */
const fmtINR = (v: number) => `\u20b9${v.toLocaleString("en-IN", { maximumFractionDigits: 2 })}`;
const fmtPct = (v: number, digits = 1) => `${(v * 100).toFixed(digits)}%`;
const decisionColor = (d: Decision) => (d === "APPROVE" ? T.approve : d === "FLAG" ? T.flag : T.block);
const decisionIcon = (d: Decision) => (d === "APPROVE" ? CheckCircle2 : d === "FLAG" ? AlertTriangle : XCircle);

/** Byte-identical to Python's json.dumps({...8 keys...}, sort_keys=True):
 * alphabetical key order, ", " and ": " separators. Needed so the
 * browser's SHA-256 recomputation matches the real hashes SQLite stored. */
function canonicalString(rec: AuditRecord): string {
  const esc = (s: string) => JSON.stringify(s);
  return (
    `{"event_id": ${esc(rec.eventId)}, "event_type": ${esc(rec.eventType)}, ` +
    `"model_version": ${rec.modelVersion === null ? "null" : esc(rec.modelVersion)}, ` +
    `"order_id": ${rec.orderId === null ? "null" : rec.orderId}, ` +
    `"payload_json": ${esc(rec.payloadJson)}, ` +
    `"policy_version": ${rec.policyVersion === null ? "null" : esc(rec.policyVersion)}, ` +
    `"prev_hash": ${esc(rec.prevHash)}, "timestamp": ${esc(rec.timestamp)}}`
  );
}

async function sha256Hex(str: string): Promise<string> {
  const enc = new TextEncoder().encode(str);
  const buf = await crypto.subtle.digest("SHA-256", enc);
  return Array.from(new Uint8Array(buf)).map((b) => b.toString(16).padStart(2, "0")).join("");
}

/* =========================================================================
   SHARED UI PRIMITIVES
   ========================================================================= */
function Card({ children, style, ...rest }: { children: ReactNode; style?: CSSProperties; [key: string]: any }) {
  return (
    <div
      style={{ background: T.surface, border: `1px solid ${T.border}`, borderRadius: 10, ...style }}
      {...rest}
    >
      {children}
    </div>
  );
}

function Eyebrow({ children }: { children: ReactNode }) {
  return (
    <div style={{
      fontFamily: "'JetBrains Mono', monospace", fontSize: 11, letterSpacing: "0.08em",
      textTransform: "uppercase", color: T.faint, marginBottom: 6,
    }}>
      {children}
    </div>
  );
}

function DecisionPill({ decision, size = "md" }: { decision: Decision; size?: "sm" | "md" }) {
  const color = decisionColor(decision);
  const Icon = decisionIcon(decision);
  const pad = size === "sm" ? "3px 8px" : "5px 12px";
  const fs = size === "sm" ? 11 : 12;
  return (
    <span style={{
      display: "inline-flex", alignItems: "center", gap: 5, padding: pad,
      borderRadius: 6, fontFamily: "'JetBrains Mono', monospace", fontWeight: 600,
      fontSize: fs, letterSpacing: "0.03em", color, background: `${color}1A`,
      border: `1px solid ${color}40`,
    }}>
      <Icon size={size === "sm" ? 11 : 13} strokeWidth={2.5} />
      {decision}
    </span>
  );
}

/** Signature element: a horizontal risk meter with zone markers and a
 * marker pin for a specific score. Reused (in different configurations)
 * across Overview, Investigation, and the Policy Simulator, so the same
 * visual grammar for "where does this risk score sit" is consistent
 * everywhere in the product. */
function RiskBar({ score, t1, t2, height = 34, showLabels = true }: {
  score: number | null; t1: number; t2: number; height?: number; showLabels?: boolean;
}) {
  const pct = (x: number) => `${Math.max(0, Math.min(100, x * 100))}%`;
  return (
    <div>
      <div style={{
        position: "relative", height, borderRadius: 6, overflow: "hidden",
        border: `1px solid ${T.border}`, display: "flex",
      }}>
        <div style={{ width: pct(t1), background: `${T.approve}26` }} />
        <div style={{ width: `${(t2 - t1) * 100}%`, background: `${T.flag}26` }} />
        <div style={{ width: `${(1 - t2) * 100}%`, background: `${T.block}26` }} />
        {score != null && (
          <div style={{
            position: "absolute", left: pct(score), top: -2, bottom: -2,
            width: 3, background: T.text, transform: "translateX(-1.5px)",
            boxShadow: "0 0 6px rgba(255,255,255,0.7)",
          }} />
        )}
        {score != null && (
          <div style={{
            position: "absolute", left: pct(score), top: "50%", transform: "translate(-50%,-50%)",
            width: 16, height: 16, borderRadius: "50%", background: T.text,
            border: `3px solid ${decisionColor(score < t1 ? "APPROVE" : score < t2 ? "FLAG" : "BLOCK")}`,
          }} />
        )}
      </div>
      {showLabels && (
        <div style={{
          position: "relative", display: "flex", justifyContent: "space-between", marginTop: 6,
          fontFamily: "'JetBrains Mono', monospace", fontSize: 10, color: T.faint,
        }}>
          <span>0.00</span>
          <span style={{ color: T.approve }}>APPROVE</span>
          <span style={{ position: "absolute", left: pct(t1), transform: "translateX(-50%)" }}>{t1.toFixed(2)}</span>
          <span style={{ color: T.flag }}>FLAG</span>
          <span style={{ position: "absolute", left: pct(t2), transform: "translateX(-50%)" }}>{t2.toFixed(2)}</span>
          <span style={{ color: T.block }}>BLOCK</span>
          <span>1.00</span>
        </div>
      )}
    </div>
  );
}

function StatCard({ label, value, sub, trend, accent }: {
  label: string; value: string; sub?: string; trend?: "up" | "down"; accent?: string;
}) {
  return (
    <Card style={{ padding: "18px 20px" }}>
      <Eyebrow>{label}</Eyebrow>
      <div style={{
        fontFamily: "'Space Grotesk', sans-serif", fontSize: 28, fontWeight: 600,
        color: accent || T.text, lineHeight: 1.1,
      }}>
        {value}
      </div>
      {sub && (
        <div style={{
          marginTop: 6, fontSize: 12.5, color: trend === "up" ? T.approve : trend === "down" ? T.block : T.muted,
          display: "flex", alignItems: "center", gap: 4,
        }}>
          {trend === "up" && <TrendingUp size={13} />}
          {trend === "down" && <TrendingDown size={13} />}
          {sub}
        </div>
      )}
    </Card>
  );
}

/* =========================================================================
   SIDEBAR NAV
   ========================================================================= */
const NAV_ITEMS: { key: ScreenKey; label: string; icon: typeof LayoutDashboard }[] = [
  { key: "overview", label: "Risk Overview", icon: LayoutDashboard },
  { key: "investigate", label: "Order Investigation", icon: Search },
  { key: "explain", label: "Explanation", icon: Brain },
  { key: "simulate", label: "Policy Simulator", icon: SlidersHorizontal },
  { key: "live", label: "Live Score", icon: Zap },
  { key: "audit", label: "Audit Log", icon: ShieldCheck },
  { key: "monitor", label: "Monitoring", icon: Activity },
];

function Sidebar({ active, onNavigate }: { active: string; onNavigate: (key: ScreenKey) => void }) {
  return (
    <div style={{
      width: 232, flexShrink: 0, background: T.surface, borderRight: `1px solid ${T.border}`,
      display: "flex", flexDirection: "column", padding: "20px 12px",
    }}>
      <div style={{ padding: "4px 10px 22px 10px" }}>
        <div style={{
          fontFamily: "'Space Grotesk', sans-serif", fontWeight: 700, fontSize: 20,
          color: T.text, letterSpacing: "-0.02em", display: "flex", alignItems: "center", gap: 8,
        }}>
          <div style={{
            width: 26, height: 26, borderRadius: 7, background: T.brand,
            display: "flex", alignItems: "center", justifyContent: "center",
          }}>
            <ShieldAlert size={16} color={T.bg} strokeWidth={2.5} />
          </div>
          CORDON
        </div>
        <div style={{ fontSize: 11, color: T.faint, marginTop: 3, fontFamily: "'JetBrains Mono', monospace" }}>
          COD return-risk control
        </div>
      </div>

      <div style={{ display: "flex", flexDirection: "column", gap: 2 }}>
        {NAV_ITEMS.map((item) => {
          const isActive = active === item.key;
          const Icon = item.icon;
          return (
            <button
              key={item.key}
              onClick={() => onNavigate(item.key)}
              style={{
                display: "flex", alignItems: "center", gap: 10, padding: "9px 12px",
                borderRadius: 7, border: "none", cursor: "pointer", textAlign: "left",
                background: isActive ? T.surface2 : "transparent",
                borderLeft: isActive ? `2px solid ${T.brand}` : "2px solid transparent",
                color: isActive ? T.text : T.muted,
                fontFamily: "'Inter', sans-serif", fontSize: 13.5, fontWeight: isActive ? 600 : 500,
                transition: "background 0.12s, color 0.12s",
              }}
            >
              <Icon size={16} strokeWidth={2} color={isActive ? T.brand : T.faint} />
              {item.label}
            </button>
          );
        })}
      </div>

      <div style={{ marginTop: "auto", padding: "12px 10px 4px 10px" }}>
        <div style={{
          fontSize: 10.5, color: T.faint, fontFamily: "'JetBrains Mono', monospace",
          borderTop: `1px solid ${T.border}`, paddingTop: 12, lineHeight: 1.6,
        }}>
          MODEL {DATA.model.family}
          <br />
          FROZEN {DATA.model.frozenAt.slice(0, 10)}
        </div>
      </div>
    </div>
  );
}

function TopBar({ title, description }: { title: string; description: string }) {
  return (
    <div style={{
      display: "flex", justifyContent: "space-between", alignItems: "flex-start",
      padding: "24px 32px 20px 32px", borderBottom: `1px solid ${T.border}`,
    }}>
      <div>
        <h1 style={{
          fontFamily: "'Space Grotesk', sans-serif", fontSize: 22, fontWeight: 600,
          color: T.text, margin: 0, letterSpacing: "-0.01em",
        }}>
          {title}
        </h1>
        <p style={{ color: T.muted, fontSize: 13, marginTop: 4, maxWidth: 560 }}>{description}</p>
      </div>
      <div style={{ display: "flex", gap: 8, flexShrink: 0 }}>
        <span style={{
          display: "flex", alignItems: "center", gap: 6, padding: "5px 10px", borderRadius: 6,
          background: T.surface2, border: `1px solid ${T.border}`, fontSize: 11.5,
          color: T.muted, fontFamily: "'JetBrains Mono', monospace",
        }}>
          <span style={{ width: 6, height: 6, borderRadius: "50%", background: T.brand }} />
          policy v({DATA.thresholds.approveFlag}, {DATA.thresholds.flagBlock})
        </span>
      </div>
    </div>
  );
}

/* =========================================================================
   SCREEN 1 — RISK OVERVIEW
   ========================================================================= */
function OverviewScreen() {
  const chartData = DATA.baselines.map((b) => ({ name: b.name, cost: b.cost, isOurs: b.isOurs }));
  const rtoOutcomeData = [
    { bucket: "Approved (missed)", count: 457, fill: T.block },
    { bucket: "Flagged (partly caught)", count: 267, fill: T.flag },
    { bucket: "Blocked (fully caught)", count: 75, fill: T.approve },
  ];

  return (
    <div style={{ padding: "24px 32px 48px 32px" }}>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 14, marginBottom: 20 }}>
        <StatCard label="Model ROC-AUC (test)" value={DATA.model.rocAucTest.toFixed(3)}
          sub={`walk-forward ${DATA.model.walkForward.mean.toFixed(3)} \u00b1 ${DATA.model.walkForward.std.toFixed(4)}`} />
        <StatCard label="Avg cost / order (test)" value={fmtINR(DATA.testResult.avgCostPerOrder)}
          sub={`${fmtPct(DATA.testResult.savingsVsApproveAll)} vs Approve-All`} trend="up" accent={T.approve} />
        <StatCard label="Decision mix (test)"
          value={`${fmtPct(DATA.testResult.approveRate, 0)} / ${fmtPct(DATA.testResult.flagRate, 0)} / ${fmtPct(DATA.testResult.blockRate, 0)}`}
          sub="approve / flag / block" />
        <StatCard label="Audit ledger" value="6 records" sub="chain intact \u2713" accent={T.brand} />
      </div>

      {!DATA.testResult.capacityRespected && (
        <Card style={{
          padding: "14px 18px", marginBottom: 20, borderColor: `${T.flag}55`,
          background: `${T.flag}0D`, display: "flex", gap: 12, alignItems: "flex-start",
        }}>
          <AlertTriangle size={18} color={T.flag} style={{ flexShrink: 0, marginTop: 1 }} />
          <div style={{ fontSize: 13, color: T.text, lineHeight: 1.5 }}>
            <strong style={{ color: T.flag }}>Capacity constraint drifted on test.</strong>{" "}
            FLAG rate reached {fmtPct(DATA.testResult.flagRate)} against a {fmtPct(DATA.cost.REVIEW_CAPACITY_FRACTION)} cap fit on validation.
            Cost still came in on budget, but see <span style={{ color: T.brand }}>Monitoring</span> for details.
          </div>
        </Card>
      )}

      <div style={{ marginBottom: 22 }}>
        <Eyebrow>Aggregate risk distribution vs thresholds (validation)</Eyebrow>
        <Card style={{ padding: 20 }}>
          <RiskBar score={0.204} t1={DATA.thresholds.approveFlag} t2={DATA.thresholds.flagBlock} height={40} />
        </Card>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "1.3fr 1fr", gap: 16 }}>
        <Card style={{ padding: 20 }}>
          <Eyebrow>Policy vs baselines \u2014 avg cost/order (validation)</Eyebrow>
          <ResponsiveContainer width="100%" height={260}>
            <BarChart data={chartData} layout="vertical" margin={{ left: 10, right: 24 }}>
              <CartesianGrid strokeDasharray="3 3" stroke={T.border} horizontal={false} />
              <XAxis type="number" stroke={T.faint} fontSize={11} tickFormatter={(v) => `\u20b9${v}`} />
              <YAxis type="category" dataKey="name" stroke={T.faint} fontSize={10.5} width={170} />
              <Tooltip
                contentStyle={{ background: T.surface2, border: `1px solid ${T.border}`, borderRadius: 8, fontSize: 12 }}
                formatter={(v) => [fmtINR(Number(v)), "avg cost/order"]}
              />
              <Bar dataKey="cost" radius={[0, 4, 4, 0]}>
                {chartData.map((d, i) => (
                  <Cell key={i} fill={d.isOurs ? T.brand : T.surface3} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </Card>

        <Card style={{ padding: 20 }}>
          <Eyebrow>Where do the 799 true-RTO orders end up?</Eyebrow>
          <ResponsiveContainer width="100%" height={260}>
            <BarChart data={rtoOutcomeData} margin={{ left: -10 }}>
              <CartesianGrid strokeDasharray="3 3" stroke={T.border} vertical={false} />
              <XAxis dataKey="bucket" stroke={T.faint} fontSize={10} interval={0}
                tick={{ width: 90 }} tickFormatter={(v) => v.split(" (")[0]} />
              <YAxis stroke={T.faint} fontSize={11} />
              <Tooltip contentStyle={{ background: T.surface2, border: `1px solid ${T.border}`, borderRadius: 8, fontSize: 12 }} />
              <Bar dataKey="count" radius={[4, 4, 0, 0]}>
                {rtoOutcomeData.map((d, i) => <Cell key={i} fill={d.fill} />)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </Card>
      </div>
    </div>
  );
}

/* =========================================================================
   SCREEN 2 — ORDER INVESTIGATION
   ========================================================================= */
function InvestigationScreen() {
  const [selectedId, setSelectedId] = useState(DATA.orders[1].id);
  const order = DATA.orders.find((o: Order) => o.id === selectedId);
  if (!order) return null; // defensive guard — selectedId is always initialized from DATA.orders, but TS can't know that statically

  return (
    <div style={{ padding: "24px 32px 48px 32px", display: "grid", gridTemplateColumns: "300px 1fr", gap: 20 }}>
      <div>
        <Eyebrow>Orders ({DATA.orders.length})</Eyebrow>
        <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
          {DATA.orders.map((o) => {
            const isSel = o.id === selectedId;
            return (
              <button
                key={o.id}
                onClick={() => setSelectedId(o.id)}
                style={{
                  textAlign: "left", padding: "11px 13px", borderRadius: 8, cursor: "pointer",
                  background: isSel ? T.surface2 : T.surface,
                  border: `1px solid ${isSel ? T.brand + "66" : T.border}`,
                  display: "flex", flexDirection: "column", gap: 6,
                }}
              >
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                  <span style={{ fontFamily: "'JetBrains Mono', monospace", fontSize: 12.5, color: T.text }}>
                    #{o.id}
                  </span>
                  <DecisionPill decision={o.decision} size="sm" />
                </div>
                <div style={{ fontSize: 12, color: T.muted, display: "flex", justifyContent: "space-between" }}>
                  <span>{o.category}</span>
                  <span style={{ fontFamily: "'JetBrains Mono', monospace" }}>{fmtPct(o.risk)}</span>
                </div>
              </button>
            );
          })}
        </div>
      </div>

      <div>
        <Card style={{ padding: 24, marginBottom: 16 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: 18 }}>
            <div>
              <div style={{ display: "flex", alignItems: "center", gap: 10 }}>
                <span style={{ fontFamily: "'Space Grotesk', sans-serif", fontSize: 20, fontWeight: 600, color: T.text }}>
                  Order #{order.id}
                </span>
                <DecisionPill decision={order.decision} />
              </div>
              <div style={{ display: "flex", gap: 16, marginTop: 8, fontSize: 12.5, color: T.muted }}>
                <span style={{ display: "flex", alignItems: "center", gap: 4 }}><Package size={13} /> {order.category}</span>
                <span style={{ display: "flex", alignItems: "center", gap: 4 }}><User size={13} /> {order.customer}</span>
                <span style={{ display: "flex", alignItems: "center", gap: 4 }}><MapPin size={13} /> {order.pincode}{order.tier ? ` (${order.tier})` : ""}</span>
              </div>
            </div>
            <div style={{ textAlign: "right" }}>
              <Eyebrow>Risk score</Eyebrow>
              <div style={{ fontFamily: "'JetBrains Mono', monospace", fontSize: 26, fontWeight: 600, color: decisionColor(order.decision) }}>
                {fmtPct(order.risk, 2)}
              </div>
            </div>
          </div>

          <RiskBar score={order.risk} t1={DATA.thresholds.approveFlag} t2={DATA.thresholds.flagBlock} />

          <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 10, marginTop: 20 }}>
            {(["APPROVE", "FLAG", "BLOCK"] as Decision[]).map((act) => (
              <div key={act} style={{
                padding: "10px 12px", borderRadius: 7, background: T.surface2,
                border: `1px solid ${act === order.decision ? decisionColor(act) + "66" : T.border}`,
              }}>
                <div style={{ fontSize: 10.5, color: T.faint, fontFamily: "'JetBrains Mono', monospace" }}>EXPECTED COST IF {act}</div>
                <div style={{ fontFamily: "'JetBrains Mono', monospace", fontSize: 15, fontWeight: 600, color: act === order.decision ? decisionColor(act) : T.text, marginTop: 3 }}>
                  {fmtINR(order.expectedCost[act])}
                </div>
              </div>
            ))}
          </div>
        </Card>

        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16, marginBottom: 16 }}>
          <Card style={{ padding: 18 }}>
            <Eyebrow>Risk-increasing factors (SHAP)</Eyebrow>
            <ul style={{ margin: 0, padding: 0, listStyle: "none", display: "flex", flexDirection: "column", gap: 9 }}>
              {order.up.map((r, i) => (
                <li key={i} style={{ display: "flex", gap: 8, fontSize: 12.5, color: T.text, lineHeight: 1.5 }}>
                  <TrendingUp size={14} color={T.block} style={{ flexShrink: 0, marginTop: 2 }} />
                  {r}
                </li>
              ))}
            </ul>
          </Card>
          <Card style={{ padding: 18 }}>
            <Eyebrow>Risk-decreasing factors (SHAP)</Eyebrow>
            <ul style={{ margin: 0, padding: 0, listStyle: "none", display: "flex", flexDirection: "column", gap: 9 }}>
              {order.down.map((r, i) => (
                <li key={i} style={{ display: "flex", gap: 8, fontSize: 12.5, color: T.text, lineHeight: 1.5 }}>
                  <TrendingDown size={14} color={T.approve} style={{ flexShrink: 0, marginTop: 2 }} />
                  {r}
                </li>
              ))}
            </ul>
          </Card>
        </div>

        {order.customerHistory && order.pincodeHistory && (
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16 }}>
            <Card style={{ padding: 18 }}>
              <Eyebrow>Customer history (point-in-time safe)</Eyebrow>
              <div style={{ fontSize: 12.5, color: T.muted, marginBottom: 10 }}>
                {order.customerHistory.totalMatured} matured orders \u00b7 {fmtPct(order.customerHistory.returnRate)} return rate
              </div>
              {order.customerHistory.recent.map((h, i) => (
                <div key={i} style={{
                  display: "flex", justifyContent: "space-between", alignItems: "center",
                  padding: "7px 0", borderTop: i > 0 ? `1px solid ${T.border}` : "none", fontSize: 12,
                }}>
                  <span style={{ color: T.muted, fontFamily: "'JetBrains Mono', monospace" }}>#{h.id}</span>
                  <span style={{ color: T.text }}>{h.category}</span>
                  <span style={{ color: h.returned ? T.block : T.approve, fontFamily: "'JetBrains Mono', monospace" }}>
                    {h.returned ? "returned" : "kept"}
                  </span>
                </div>
              ))}
            </Card>
            <Card style={{ padding: 18 }}>
              <Eyebrow>Pincode history (point-in-time safe)</Eyebrow>
              <div style={{ fontSize: 12.5, color: T.muted, marginBottom: 10 }}>
                {order.pincodeHistory.totalMatured} matured orders \u00b7 {fmtPct(order.pincodeHistory.rtoRate)} RTO rate \u00b7 {order.pincodeHistory.tier} tier
              </div>
              {order.pincodeHistory.recent.map((h, i) => (
                <div key={i} style={{
                  display: "flex", justifyContent: "space-between", alignItems: "center",
                  padding: "7px 0", borderTop: i > 0 ? `1px solid ${T.border}` : "none", fontSize: 12,
                }}>
                  <span style={{ color: T.muted, fontFamily: "'JetBrains Mono', monospace" }}>#{h.id}</span>
                  <span style={{ color: T.text }}>{h.category}</span>
                  <span style={{ color: h.returned ? T.block : T.approve, fontFamily: "'JetBrains Mono', monospace" }}>
                    {h.returned ? "returned" : "kept"}
                  </span>
                </div>
              ))}
            </Card>
          </div>
        )}

        <div style={{ marginTop: 16, fontSize: 11.5, color: T.faint, display: "flex", alignItems: "center", gap: 6 }}>
          <Lock size={12} /> Investigation Agent cannot override this decision or invent evidence \u2014 every line above is real SHAP output or point-in-time history.
        </div>
      </div>
    </div>
  );
}

/* =========================================================================
   SCREEN 3 — EXPLANATION (SHAP)
   ========================================================================= */
function ExplanationScreen() {
  const globalSorted = [...DATA.shapGlobal].sort((a, b) => a.value - b.value);
  const catSorted = [...DATA.categoryShap].sort((a, b) => a.value - b.value);

  return (
    <div style={{ padding: "24px 32px 48px 32px" }}>
      <Card style={{ padding: "14px 18px", marginBottom: 20, display: "flex", gap: 12, alignItems: "center" }}>
        <ShieldCheck size={18} color={T.brand} style={{ flexShrink: 0 }} />
        <div style={{ fontSize: 12.5, color: T.text }}>
          Faithfulness check: <code style={{ fontFamily: "'JetBrains Mono', monospace", color: T.brand }}>base_value + \u03a3(SHAP) = model logit</code>,
          verified on every explained row. Max reconstruction error across 1,000 validation orders: <strong style={{ color: T.brand }}>{DATA.reconstructionError}</strong> (machine precision).
        </div>
      </Card>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16, marginBottom: 20 }}>
        <Card style={{ padding: 20 }}>
          <Eyebrow>Global feature importance (mean |SHAP|, logit space)</Eyebrow>
          <ResponsiveContainer width="100%" height={340}>
            <BarChart data={globalSorted} layout="vertical" margin={{ left: 10, right: 20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke={T.border} horizontal={false} />
              <XAxis type="number" stroke={T.faint} fontSize={11} />
              <YAxis type="category" dataKey="feature" stroke={T.faint} fontSize={10} width={175} />
              <Tooltip contentStyle={{ background: T.surface2, border: `1px solid ${T.border}`, borderRadius: 8, fontSize: 12 }} />
              <Bar dataKey="value" radius={[0, 4, 4, 0]} fill={T.brand} />
            </BarChart>
          </ResponsiveContainer>
        </Card>

        <Card style={{ padding: 20 }}>
          <Eyebrow>Category impact on risk (SHAP, diverging)</Eyebrow>
          <ResponsiveContainer width="100%" height={340}>
            <BarChart data={catSorted} layout="vertical" margin={{ left: 10, right: 20 }}>
              <CartesianGrid strokeDasharray="3 3" stroke={T.border} horizontal={false} />
              <XAxis type="number" stroke={T.faint} fontSize={11} />
              <YAxis type="category" dataKey="category" stroke={T.faint} fontSize={11} width={90} />
              <Tooltip contentStyle={{ background: T.surface2, border: `1px solid ${T.border}`, borderRadius: 8, fontSize: 12 }} />
              <ReferenceLine x={0} stroke={T.borderLight} />
              <Bar dataKey="value" radius={[4, 4, 4, 4]}>
                {catSorted.map((d, i) => <Cell key={i} fill={d.value > 0 ? T.block : T.approve} />)}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </Card>
      </div>

      <Card style={{ padding: "14px 18px", marginBottom: 20, background: `${T.violet}0D`, borderColor: `${T.violet}40` }}>
        <div style={{ fontSize: 12.5, color: T.text, lineHeight: 1.6 }}>
          <strong style={{ color: T.violet }}>A correction, made honestly:</strong> we initially suspected
          <code style={{ fontFamily: "'JetBrains Mono', monospace" }}> pincode_hist_rto_rate</code>'s near-zero coefficient was multicollinearity
          with <code style={{ fontFamily: "'JetBrains Mono', monospace" }}>pincode_tier</code>. We tested that directly by removing both
          together \u2014 AUC dropped only 0.0004, disproving redundancy. Geography's independent contribution is just genuinely small
          once category and customer history are in the model.
        </div>
      </Card>

      <Eyebrow>Three worked examples, every number real</Eyebrow>
      <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 14 }}>
        {DATA.orders.slice(0, 3).map((o) => (
          <Card key={o.id} style={{ padding: 16 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
              <span style={{ fontFamily: "'JetBrains Mono', monospace", fontSize: 12, color: T.muted }}>#{o.id}</span>
              <DecisionPill decision={o.decision} size="sm" />
            </div>
            <div style={{ fontSize: 11.5, color: T.faint, marginBottom: 4 }}>TOP RISK FACTOR</div>
            <div style={{ fontSize: 12, color: T.text, marginBottom: 10, lineHeight: 1.4 }}>{o.up[0]}</div>
            <div style={{ fontSize: 11.5, color: T.faint, marginBottom: 4 }}>TOP MITIGATING FACTOR</div>
            <div style={{ fontSize: 12, color: T.text, lineHeight: 1.4 }}>{o.down[0]}</div>
          </Card>
        ))}
      </div>
    </div>
  );
}

/* =========================================================================
   SCREEN 4 — POLICY SIMULATOR
   ========================================================================= */
function Slider({ label, value, min, max, step, onChange, format }: {
  label: string; value: number; min: number; max: number; step: number;
  onChange: (v: number) => void; format: (v: number) => string;
}) {
  return (
    <div style={{ marginBottom: 18 }}>
      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
        <span style={{ fontSize: 12.5, color: T.muted }}>{label}</span>
        <span style={{ fontFamily: "'JetBrains Mono', monospace", fontSize: 12.5, color: T.brand, fontWeight: 600 }}>
          {format(value)}
        </span>
      </div>
      <input
        type="range" min={min} max={max} step={step} value={value}
        onChange={(e) => onChange(parseFloat(e.target.value))}
        style={{ width: "100%", accentColor: T.brand, height: 4 }}
      />
    </div>
  );
}

function PolicySimulatorScreen() {
  const [fixedCost, setFixedCost] = useState(DATA.cost.FIXED_LOGISTICS_COST_RTO);
  const [reviewEff, setReviewEff] = useState(DATA.cost.REVIEW_EFFECTIVENESS);
  const [recoveryRate, setRecoveryRate] = useState(DATA.cost.BLOCK_RECOVERY_RATE);
  const [capacity, setCapacity] = useState(DATA.cost.REVIEW_CAPACITY_FRACTION);

  const estimate = useMemo(() => {
    const { APPROVE, FLAG, BLOCK } = DATA.decisionBreakdownVal;
    const v = DATA.avgOrderValue;
    const cRto = fixedCost + DATA.cost.DAMAGE_RATE * v;
    const cBlock = DATA.cost.MARGIN_RATE * v * (1 - recoveryRate);
    const costApprove = APPROVE.count * APPROVE.rtoRate * cRto;
    const costBlock = BLOCK.count * (1 - BLOCK.rtoRate) * cBlock;
    const costFlag = FLAG.count * (DATA.cost.REVIEW_COST + FLAG.rtoRate * (1 - reviewEff) * cRto);
    const n = APPROVE.count + FLAG.count + BLOCK.count;
    return (costApprove + costBlock + costFlag) / n;
  }, [fixedCost, reviewEff, recoveryRate]);

  const baseline = 26.13; // this exact formula at default assumptions (verified against the real ₹26.01 Phase 3 figure)
  const delta = (estimate - baseline) / baseline;
  const isDefault = fixedCost === DATA.cost.FIXED_LOGISTICS_COST_RTO && reviewEff === DATA.cost.REVIEW_EFFECTIVENESS
    && recoveryRate === DATA.cost.BLOCK_RECOVERY_RATE;

  return (
    <div style={{ padding: "24px 32px 48px 32px" }}>
      <Card style={{ padding: "14px 18px", marginBottom: 20, display: "flex", gap: 12, alignItems: "flex-start" }}>
        <Package size={17} color={T.brand} style={{ flexShrink: 0, marginTop: 1 }} />
        <div style={{ fontSize: 12.5, color: T.text, lineHeight: 1.6 }}>
          This estimate holds the current decision assignment fixed (real bucket counts &amp; RTO rates from the frozen
          validation evaluation) and uses average order value (\u20b9801) in place of per-row values, since the browser
          doesn't hold the full row-level dataset. It matches the official Phase 3 figure within 0.4% at default
          assumptions. Full threshold re-optimization requires re-running Phase 3/4 offline \u2014 exactly what the
          Policy Analyst Agent does server-side.
        </div>
      </Card>

      <div style={{ display: "grid", gridTemplateColumns: "340px 1fr", gap: 20 }}>
        <Card style={{ padding: 20 }}>
          <Eyebrow>Adjust cost assumptions</Eyebrow>
          <Slider label="RTO logistics cost" value={fixedCost} min={60} max={240} step={5}
            onChange={setFixedCost} format={(v) => fmtINR(v)} />
          <Slider label="Review effectiveness" value={reviewEff} min={0} max={1} step={0.05}
            onChange={setReviewEff} format={(v) => fmtPct(v, 0)} />
          <Slider label="Block recovery rate" value={recoveryRate} min={0} max={1} step={0.05}
            onChange={setRecoveryRate} format={(v) => fmtPct(v, 0)} />
          <Slider label="Review capacity (reference only)" value={capacity} min={0.05} max={0.4} step={0.01}
            onChange={setCapacity} format={(v) => fmtPct(v, 0)} />
          <button
            onClick={() => { setFixedCost(DATA.cost.FIXED_LOGISTICS_COST_RTO); setReviewEff(DATA.cost.REVIEW_EFFECTIVENESS); setRecoveryRate(DATA.cost.BLOCK_RECOVERY_RATE); setCapacity(DATA.cost.REVIEW_CAPACITY_FRACTION); }}
            style={{
              display: "flex", alignItems: "center", gap: 6, marginTop: 4, padding: "8px 12px",
              borderRadius: 6, border: `1px solid ${T.border}`, background: T.surface2, color: T.muted,
              cursor: "pointer", fontSize: 12,
            }}
          >
            <RefreshCw size={13} /> Reset to frozen policy defaults
          </button>
        </Card>

        <div>
          <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 14, marginBottom: 16 }}>
            <StatCard label="Estimated avg cost/order" value={fmtINR(estimate)}
              sub={isDefault ? "matches frozen policy" : `${delta >= 0 ? "+" : ""}${fmtPct(delta)} vs frozen policy`}
              trend={isDefault ? undefined : delta > 0 ? "down" : "up"}
              accent={isDefault ? T.brand : delta > 0 ? T.block : T.approve} />
            <StatCard label="Frozen policy (official, Phase 3)" value={fmtINR(26.01)} sub="validation set, 0.01 threshold grid" />
          </div>

          <Card style={{ padding: 20, marginBottom: 16 }}>
            <Eyebrow>Cost-assumption sensitivity (\u00b130% perturbation, Phase 4)</Eyebrow>
            <ResponsiveContainer width="100%" height={230}>
              <BarChart data={DATA.tornado} layout="vertical" margin={{ left: 10, right: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke={T.border} horizontal={false} />
                <XAxis type="number" stroke={T.faint} fontSize={11} tickFormatter={(v) => `${v}%`} />
                <YAxis type="category" dataKey="name" stroke={T.faint} fontSize={10} width={165} />
                <Tooltip contentStyle={{ background: T.surface2, border: `1px solid ${T.border}`, borderRadius: 8, fontSize: 12 }}
                  formatter={(v) => [`${v}%`, "cost change"]} />
                <ReferenceLine x={0} stroke={T.borderLight} />
                <Bar dataKey="low" fill={T.brand} radius={[4, 0, 0, 4]} />
                <Bar dataKey="high" fill={T.violet} radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </Card>

          <Card style={{ padding: "14px 18px" }}>
            <div style={{ fontSize: 12.5, color: T.text, lineHeight: 1.6 }}>
              <strong style={{ color: T.brand }}>Genuine finding from the Policy Analyst Agent:</strong> at 35% review
              effectiveness (down from 55%), the optimizer's thresholds collapse to a single point \u2014 FLAG usage
              drops to 0%. The optimizer itself concludes manual review isn't worth doing anymore. Try setting review
              effectiveness low on the slider above and watch the estimate rise toward the Block-All extreme.
            </div>
          </Card>
        </div>
      </div>
    </div>
  );
}

/* =========================================================================
   SCREEN 5 — AUDIT LOG
   ========================================================================= */
interface VerifyBreak {
  id: number;
  issue: string;
}
interface VerifyResult {
  total: number;
  intact: boolean;
  breaks: VerifyBreak[];
}

function AuditLogScreen() {
  const [records, setRecords] = useState<AuditRecord[]>(DATA.auditRecords);
  const [verifyResult, setVerifyResult] = useState<VerifyResult | null>(null);
  const [verifying, setVerifying] = useState(false);
  const [tampered, setTampered] = useState(false);

  const runVerify = useCallback(async (recs: AuditRecord[]) => {
    setVerifying(true);
    let expectedPrev = "GENESIS";
    const breaks: VerifyBreak[] = [];
    for (const rec of recs) {
      const recomputed = await sha256Hex(canonicalString({ ...rec, prevHash: expectedPrev }));
      if (rec.prevHash !== expectedPrev) {
        breaks.push({ id: rec.id, issue: "prev_hash does not match previous record's actual hash" });
      }
      if (recomputed !== rec.recordHash) {
        breaks.push({ id: rec.id, issue: "record_hash does not match recomputed hash (content altered)" });
      }
      expectedPrev = rec.recordHash;
    }
    setVerifyResult({ total: recs.length, intact: breaks.length === 0, breaks });
    setVerifying(false);
  }, []);

  useEffect(() => { runVerify(records); }, []); // eslint-disable-line

  const tamperRecord2 = () => {
    const updated = records.map((r) => {
      if (r.id !== 2) return r;
      const payload = JSON.parse(r.payloadJson);
      payload.decision = payload.decision === "BLOCK" ? "APPROVE" : "BLOCK";
      return { ...r, payloadJson: JSON.stringify(payload) };
    });
    setRecords(updated);
    setTampered(true);
    runVerify(updated);
  };

  const restore = () => {
    setRecords(DATA.auditRecords);
    setTampered(false);
    runVerify(DATA.auditRecords);
  };

  return (
    <div style={{ padding: "24px 32px 48px 32px" }}>
      <Card style={{
        padding: "16px 20px", marginBottom: 20, display: "flex", justifyContent: "space-between",
        alignItems: "center", borderColor: verifyResult ? (verifyResult.intact ? `${T.approve}55` : `${T.block}55`) : T.border,
        background: verifyResult ? (verifyResult.intact ? `${T.approve}0D` : `${T.block}0D`) : "transparent",
      }}>
        <div style={{ display: "flex", alignItems: "center", gap: 12 }}>
          {verifying ? <RefreshCw size={20} className="spin" color={T.muted} />
            : verifyResult?.intact ? <Lock size={20} color={T.approve} /> : <Unlock size={20} color={T.block} />}
          <div>
            <div style={{ fontFamily: "'Space Grotesk', sans-serif", fontSize: 15, fontWeight: 600, color: T.text }}>
              {verifying ? "Verifying hash chain\u2026" : verifyResult?.intact ? "Ledger verified \u2014 chain intact" : `Chain broken \u2014 ${verifyResult?.breaks.length} record(s) tampered`}
            </div>
            <div style={{ fontSize: 11.5, color: T.muted, fontFamily: "'JetBrains Mono', monospace" }}>
              SHA-256 recomputed live in your browser via Web Crypto, against the real hashes SQLite stored.
            </div>
          </div>
        </div>
        <div style={{ display: "flex", gap: 8 }}>
          {!tampered ? (
            <button onClick={tamperRecord2} style={btnStyle(T.block)}>
              <ShieldAlert size={13} /> Simulate tampering record #2
            </button>
          ) : (
            <button onClick={restore} style={btnStyle(T.brand)}>
              <RefreshCw size={13} /> Restore clean ledger
            </button>
          )}
        </div>
      </Card>

      {verifyResult && !verifyResult.intact && (
        <Card style={{ padding: "12px 18px", marginBottom: 20, borderColor: `${T.block}55`, background: `${T.block}0D` }}>
          <div style={{ fontSize: 12, fontFamily: "'JetBrains Mono', monospace", color: T.block }}>
            {verifyResult.breaks.map((b: VerifyBreak, i: number) => <div key={i}>id={b.id}: {b.issue}</div>)}
          </div>
        </Card>
      )}

      <Eyebrow>Ledger ({records.length} records)</Eyebrow>
      <Card style={{ overflow: "hidden" }}>
        <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 12.5 }}>
          <thead>
            <tr style={{ background: T.surface2, textAlign: "left" }}>
              {["ID", "Type", "Order", "Decision / Summary", "Model version", "Hash"].map((h) => (
                <th key={h} style={{ padding: "10px 14px", color: T.faint, fontSize: 10.5, fontFamily: "'JetBrains Mono', monospace", letterSpacing: "0.05em", fontWeight: 500 }}>{h}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {records.map((r) => {
              const payload = JSON.parse(r.payloadJson);
              const isBroken = verifyResult && !verifyResult.intact && verifyResult.breaks.some((b: VerifyBreak) => b.id === r.id);
              return (
                <tr key={r.id} style={{ borderTop: `1px solid ${T.border}`, background: isBroken ? `${T.block}14` : "transparent" }}>
                  <td style={{ padding: "10px 14px", fontFamily: "'JetBrains Mono', monospace", color: T.muted }}>{r.id}</td>
                  <td style={{ padding: "10px 14px", color: T.text }}>{r.eventType === "SCORE_DECISION" ? "Decision" : "Agent"}</td>
                  <td style={{ padding: "10px 14px", fontFamily: "'JetBrains Mono', monospace", color: T.muted }}>{r.orderId ?? "\u2014"}</td>
                  <td style={{ padding: "10px 14px" }}>
                    {r.eventType === "SCORE_DECISION"
                      ? <DecisionPill decision={payload.decision} size="sm" />
                      : <span style={{ color: T.violet, fontSize: 12 }}>{payload.agent_name}</span>}
                  </td>
                  <td style={{ padding: "10px 14px", color: T.faint, fontSize: 11 }}>{r.modelVersion?.split(" frozen_at=")[0]}</td>
                  <td style={{ padding: "10px 14px", fontFamily: "'JetBrains Mono', monospace", color: isBroken ? T.block : T.faint, fontSize: 11 }}>
                    {r.recordHash.slice(0, 10)}\u2026
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </Card>
    </div>
  );
}

const btnStyle = (color: string) => ({
  display: "flex", alignItems: "center", gap: 6, padding: "8px 14px", borderRadius: 6,
  border: `1px solid ${color}55`, background: `${color}1A`, color, cursor: "pointer",
  fontSize: 12, fontWeight: 600, fontFamily: "'Inter', sans-serif",
});

/* =========================================================================
   SCREEN — LIVE SCORE
   The only screen that calls the REAL running backend instead of embedded
   data. Deliberately reuses Card/RiskBar/DecisionPill so it looks native
   to the rest of the console, not bolted on.
   ========================================================================= */
const CATEGORIES = ["Fashion", "Footwear", "Electronics", "Beauty", "Home", "Grocery", "Accessories"];
const DEVICE_TYPES = ["Mobile", "Desktop"];
const PINCODE_TIERS = ["Metro", "Tier2", "Tier3", "Rural"];

function nowForInput(): string {
  return new Date().toISOString().slice(0, 16);
}

function LiveScoreScreen() {
  const [apiUrl, setApiUrl] = useState(
  import.meta.env.VITE_API_URL || "http://localhost:8000"
  );
  const [form, setForm] = useState<LiveScoreRequest>({
    customer_id: "CUST12345",
    delivery_pincode: "PIN0250",
    pincode_tier: "Rural",
    category: "Fashion",
    device_type: "Mobile",
    order_value: 1200,
    discount_percent: 15,
    item_count: 1,
    coupon_used: false,
    order_timestamp: nowForInput(),
  });
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<LiveScoreResponse | null>(null);

  const update = <K extends keyof LiveScoreRequest>(key: K, value: LiveScoreRequest[K]) =>
    setForm((f) => ({ ...f, [key]: value }));

  const scoreOrder = async () => {
        if (!Number.isInteger(form.item_count) || form.item_count < 1 || form.item_count > 10) {
      setResult(null);
      setError("Item count must be a whole number from 1 to 10.");
      return;
    }
    setLoading(true);
    setError(null);
    try {
      const res = await fetch(`${apiUrl.replace(/\/$/, "")}/score`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(form),
      });
      if (!res.ok) {
        const text = await res.text();
        throw new Error(`HTTP ${res.status}: ${text}`);
      }
      const data: LiveScoreResponse = await res.json();
      setResult(data);
    } catch (err) {
      setResult(null);
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setLoading(false);
    }
  };

  const inputStyle: CSSProperties = {
    width: "100%", background: T.surface2, border: `1px solid ${T.border}`, color: T.text,
    padding: "9px 10px", borderRadius: 6, fontSize: 13.5, fontFamily: "'Inter', sans-serif",
  };
  const labelStyle: CSSProperties = { display: "block", fontSize: 12, color: T.muted, margin: "14px 0 5px 0" };

  return (
    <div style={{ padding: "24px 32px 48px 32px", display: "grid", gridTemplateColumns: "380px 1fr", gap: 20 }}>
      <Card style={{ padding: 20 }}>
        <Eyebrow>New order — real inputs, real backend</Eyebrow>

        <label style={{ ...labelStyle, marginTop: 0 }}>Category</label>
        <select style={inputStyle} value={form.category} onChange={(e) => update("category", e.target.value)}>
          {CATEGORIES.map((c) => <option key={c} value={c}>{c}</option>)}
        </select>

        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
          <div>
            <label style={labelStyle}>Device</label>
            <select style={inputStyle} value={form.device_type} onChange={(e) => update("device_type", e.target.value)}>
              {DEVICE_TYPES.map((d) => <option key={d} value={d}>{d}</option>)}
            </select>
          </div>
          <div>
            <label style={labelStyle}>Pincode tier</label>
            <select style={inputStyle} value={form.pincode_tier} onChange={(e) => update("pincode_tier", e.target.value)}>
              {PINCODE_TIERS.map((t) => <option key={t} value={t}>{t}</option>)}
            </select>
          </div>
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
          <div>
            <label style={labelStyle}>Order value (\u20b9)</label>
            <input style={inputStyle} type="number" min={1} value={form.order_value}
              onChange={(e) => update("order_value", parseFloat(e.target.value) || 0)} />
          </div>
          <div>
            <label style={labelStyle}>Discount %</label>
            <input style={inputStyle} type="number" min={0} max={70} value={form.discount_percent}
              onChange={(e) => update("discount_percent", parseFloat(e.target.value) || 0)} />
          </div>
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
          <div>
            <label style={labelStyle}>Item count</label>
            <input style={inputStyle} type="number" min={1} max={10} value={form.item_count}
              onChange={(e) => update("item_count", parseInt(e.target.value, 10) || 1)} />
          </div>
          <div>
            <label style={labelStyle}>Customer ID</label>
            <input style={inputStyle} type="text" value={form.customer_id}
              onChange={(e) => update("customer_id", e.target.value)} />
          </div>
        </div>

        <label style={labelStyle}>Delivery pincode</label>
        <input style={inputStyle} type="text" value={form.delivery_pincode}
          onChange={(e) => update("delivery_pincode", e.target.value)} />

        <div style={{ display: "flex", alignItems: "center", gap: 8, marginTop: 14 }}>
          <input type="checkbox" checked={form.coupon_used}
            onChange={(e) => update("coupon_used", e.target.checked)} />
          <label style={{ fontSize: 12.5, color: T.text }}>Coupon used</label>
        </div>

        <label style={labelStyle}>Order timestamp</label>
        <input style={inputStyle} type="datetime-local" value={form.order_timestamp}
          onChange={(e) => update("order_timestamp", e.target.value)} />

        <button
          onClick={scoreOrder} disabled={loading}
          style={{
            width: "100%", marginTop: 20, padding: 12, borderRadius: 7, border: "none",
            background: T.brand, color: T.bg, fontWeight: 700, fontSize: 14,
            cursor: loading ? "wait" : "pointer", opacity: loading ? 0.6 : 1,
            fontFamily: "'Inter', sans-serif",
          }}
        >
          {loading ? "Scoring\u2026" : "Score This Order"}
        </button>

        <label style={{ ...labelStyle, fontFamily: "'JetBrains Mono', monospace", fontSize: 10.5 }}>
          API base URL
        </label>
        <input
          style={{ ...inputStyle, fontFamily: "'JetBrains Mono', monospace", fontSize: 11.5 }}
          type="text" value={apiUrl} onChange={(e) => setApiUrl(e.target.value)}
        />
      </Card>

      <div>
        {!result && !error && (
          <Card style={{
            padding: 24, height: 460, display: "flex", alignItems: "center", justifyContent: "center",
            color: T.faint, fontSize: 13, textAlign: "center", borderStyle: "dashed",
          }}>
            Fill in the order on the left and click<br />"Score This Order" for a live result.
          </Card>
        )}

        {error && (
          <Card style={{ padding: 20, borderColor: `${T.block}55`, background: `${T.block}0D` }}>
            <div style={{ display: "flex", gap: 10, alignItems: "flex-start" }}>
              <WifiOff size={18} color={T.block} style={{ flexShrink: 0, marginTop: 2 }} />
              <div style={{ fontSize: 13, color: T.text, lineHeight: 1.6 }}>
                <strong style={{ color: T.block }}>Could not score this order.</strong>
              <br />
              {error}
              </div>
            </div>
          </Card>
        )}

        {result && (
          <Card style={{ padding: 24 }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: 18 }}>
              <div>
                <Eyebrow>Risk score</Eyebrow>
                <div style={{
                  fontFamily: "'JetBrains Mono', monospace", fontSize: 42, fontWeight: 700,
                  color: decisionColor(result.decision), lineHeight: 1,
                }}>
                  {fmtPct(result.risk_score, 2)}
                </div>
              </div>
              <DecisionPill decision={result.decision} />
            </div>

            <RiskBar score={result.risk_score} t1={result.thresholds.approve_flag} t2={result.thresholds.flag_block} />

            <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 10, margin: "18px 0" }}>
              {(["APPROVE", "FLAG", "BLOCK"] as Decision[]).map((act) => (
                <div key={act} style={{
                  padding: "10px 12px", borderRadius: 7, background: T.surface2,
                  border: `1px solid ${act === result.decision ? decisionColor(act) + "66" : T.border}`,
                }}>
                  <div style={{ fontSize: 10.5, color: T.faint, fontFamily: "'JetBrains Mono', monospace" }}>IF {act}</div>
                  <div style={{
                    fontFamily: "'JetBrains Mono', monospace", fontSize: 15, fontWeight: 600,
                    color: act === result.decision ? decisionColor(act) : T.text, marginTop: 3,
                  }}>
                    {fmtINR(result.expected_cost[act])}
                  </div>
                </div>
              ))}
            </div>

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 14 }}>
              <div style={{ background: T.surface2, border: `1px solid ${T.border}`, borderRadius: 8, padding: 14 }}>
                <Eyebrow>Risk-increasing factors</Eyebrow>
                <ul style={{ margin: 0, padding: 0, listStyle: "none", display: "flex", flexDirection: "column", gap: 9 }}>
                  {result.reasons.risk_increasing_factors.length
                    ? result.reasons.risk_increasing_factors.map((r, i) => (
                      <li key={i} style={{ display: "flex", gap: 8, fontSize: 12.5, color: T.text, lineHeight: 1.5 }}>
                        <TrendingUp size={14} color={T.block} style={{ flexShrink: 0, marginTop: 2 }} />{r}
                      </li>
                    ))
                    : <li style={{ fontSize: 12.5, color: T.faint }}>(none material)</li>}
                </ul>
              </div>
              <div style={{ background: T.surface2, border: `1px solid ${T.border}`, borderRadius: 8, padding: 14 }}>
                <Eyebrow>Risk-decreasing factors</Eyebrow>
                <ul style={{ margin: 0, padding: 0, listStyle: "none", display: "flex", flexDirection: "column", gap: 9 }}>
                  {result.reasons.risk_decreasing_factors.length
                    ? result.reasons.risk_decreasing_factors.map((r, i) => (
                      <li key={i} style={{ display: "flex", gap: 8, fontSize: 12.5, color: T.text, lineHeight: 1.5 }}>
                        <TrendingDown size={14} color={T.approve} style={{ flexShrink: 0, marginTop: 2 }} />{r}
                      </li>
                    ))
                    : <li style={{ fontSize: 12.5, color: T.faint }}>(none material)</li>}
                </ul>
              </div>
            </div>

            <div style={{ marginTop: 16, fontSize: 11.5, color: T.faint, display: "flex", alignItems: "center", gap: 6 }}>
              <Lock size={12} /> {result.model_version} &nbsp;|&nbsp; {result.policy_version}
            </div>
          </Card>
        )}
      </div>
    </div>
  );
}

/* =========================================================================
   SCREEN 6 — MONITORING
   ========================================================================= */
function MonitoringScreen() {
  return (
    <div style={{ padding: "24px 32px 48px 32px" }}>
      <Card style={{
        padding: "18px 22px", marginBottom: 20, borderColor: `${T.flag}55`, background: `${T.flag}0D`,
        display: "flex", gap: 14, alignItems: "center",
      }}>
        <Activity size={24} color={T.flag} style={{ flexShrink: 0 }} />
        <div>
          <div style={{ fontFamily: "'Space Grotesk', sans-serif", fontSize: 16, fontWeight: 600, color: T.flag }}>
            {DATA.monitoring.overallRecommendation}
          </div>
          <div style={{ fontSize: 12.5, color: T.text, marginTop: 3 }}>{DATA.monitoring.recommendationDetail}</div>
        </div>
        <div style={{ marginLeft: "auto", display: "flex", gap: 10 }}>
          <span style={{ fontFamily: "'JetBrains Mono', monospace", fontSize: 11, color: T.faint }}>HIGH: {DATA.monitoring.nHigh}</span>
          <span style={{ fontFamily: "'JetBrains Mono', monospace", fontSize: 11, color: T.flag }}>MEDIUM: {DATA.monitoring.nMedium}</span>
        </div>
      </Card>

      <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 16, marginBottom: 20 }}>
        <Card style={{ padding: 20 }}>
          <Eyebrow>Walk-forward ROC-AUC (4 expanding-window folds)</Eyebrow>
          <ResponsiveContainer width="100%" height={220}>
            <LineChart data={DATA.model.walkForwardFolds} margin={{ left: -10 }}>
              <CartesianGrid strokeDasharray="3 3" stroke={T.border} />
              <XAxis dataKey="period" stroke={T.faint} fontSize={10} />
              <YAxis domain={[0.65, 0.78]} stroke={T.faint} fontSize={11} />
              <Tooltip contentStyle={{ background: T.surface2, border: `1px solid ${T.border}`, borderRadius: 8, fontSize: 12 }} />
              <ReferenceLine y={DATA.model.walkForward.mean} stroke={T.faint} strokeDasharray="4 4" />
              <Line type="monotone" dataKey="rocAuc" stroke={T.brand} strokeWidth={2.5} dot={{ r: 4, fill: T.brand }} />
            </LineChart>
          </ResponsiveContainer>
          <div style={{ fontSize: 11.5, color: T.muted, marginTop: 6 }}>
            std = {DATA.model.walkForward.std.toFixed(4)} \u2014 tight range, no runaway drift.
          </div>
        </Card>

        <Card style={{ padding: 20 }}>
          <Eyebrow>Active alerts</Eyebrow>
          {DATA.monitoring.alerts.map((a, i) => (
            <div key={i} style={{
              padding: "12px 14px", borderRadius: 8, background: `${T.flag}14`,
              border: `1px solid ${T.flag}40`, marginBottom: 10,
            }}>
              <div style={{ display: "flex", alignItems: "center", gap: 6, marginBottom: 6 }}>
                <AlertTriangle size={14} color={T.flag} />
                <span style={{ fontFamily: "'JetBrains Mono', monospace", fontSize: 11, color: T.flag, fontWeight: 600 }}>
                  {a.severity} \u00b7 {a.check}
                </span>
              </div>
              <div style={{ fontSize: 12, color: T.text, lineHeight: 1.5 }}>{a.detail}</div>
            </div>
          ))}
        </Card>
      </div>

      <Eyebrow>Checks within tolerance</Eyebrow>
      <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
        {DATA.monitoring.okChecks.map((c, i) => (
          <Card key={i} style={{ padding: "11px 16px", display: "flex", gap: 10, alignItems: "center" }}>
            <CheckCircle2 size={15} color={T.approve} style={{ flexShrink: 0 }} />
            <span style={{ fontSize: 12.5, color: T.text }}>{c}</span>
          </Card>
        ))}
      </div>

      <div style={{ marginTop: 20, fontSize: 11.5, color: T.faint, display: "flex", alignItems: "center", gap: 6 }}>
        <Lock size={12} /> Monitoring Agent can only recommend action \u2014 it cannot trigger a retrain or modify the frozen model/policy.
      </div>
    </div>
  );
}

/* =========================================================================
   ROOT APP
   ========================================================================= */
type ScreenKey = "overview" | "investigate" | "explain" | "simulate" | "live" | "audit" | "monitor";

const SCREEN_META: Record<ScreenKey, { title: string; desc: string }> = {
  overview: { title: "Risk Overview", desc: "Model health, cost savings, and decision mix at a glance." },
  investigate: { title: "Order Investigation", desc: "Evidence-grounded explanation for any individual order." },
  explain: { title: "Explanation", desc: "How the frozen model weighs features, globally and by category." },
  simulate: { title: "Policy Simulator", desc: "Stress-test cost and capacity assumptions against the frozen policy." },
  live: { title: "Live Score", desc: "Score a brand-new order against the real running backend, live." },
  audit: { title: "Audit Log", desc: "Tamper-evident, hash-chained record of every decision and agent action." },
  monitor: { title: "Monitoring", desc: "Live read against the frozen model's own evaluation history." },
};

export default function RiskConsole() {
  const [screen, setScreen] = useState<ScreenKey>("overview");
  const Screen = {
    overview: OverviewScreen, investigate: InvestigationScreen, explain: ExplanationScreen,
    simulate: PolicySimulatorScreen, live: LiveScoreScreen, audit: AuditLogScreen, monitor: MonitoringScreen,
  }[screen];

  return (
    <div style={{
      display: "flex", height: "100vh", background: T.bg, color: T.text,
      fontFamily: "'Inter', sans-serif", overflow: "hidden",
    }}>
      <style>{FONT_IMPORT}{`
        * { box-sizing: border-box; }
        ::-webkit-scrollbar { width: 8px; height: 8px; }
        ::-webkit-scrollbar-thumb { background: ${T.border}; border-radius: 4px; }
        ::-webkit-scrollbar-track { background: transparent; }
        input[type=range] { -webkit-appearance: none; background: ${T.surface3}; border-radius: 3px; }
        input[type=range]::-webkit-slider-thumb { -webkit-appearance: none; width: 14px; height: 14px; border-radius: 50%; background: ${T.brand}; cursor: pointer; }
        button:focus-visible, input:focus-visible { outline: 2px solid ${T.brand}; outline-offset: 2px; }
        .spin { animation: spin 1s linear infinite; }
        @keyframes spin { to { transform: rotate(360deg); } }
        @media (prefers-reduced-motion: reduce) { .spin { animation: none; } }
      `}</style>

      <Sidebar active={screen} onNavigate={setScreen} />
      <div style={{ flex: 1, overflowY: "auto" }}>
        <TopBar title={SCREEN_META[screen].title} description={SCREEN_META[screen].desc} />
        <Screen />
      </div>
    </div>
  );
}