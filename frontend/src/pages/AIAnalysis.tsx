import React, { useEffect } from "react";
import { UserProfile } from "../types";
import AiCommandHero from "../components/ai/AiCommandHero";
import AiCopilotBar from "../components/ai/AiCopilotBar";
import DigitalTwinMap from "../components/ai/DigitalTwinMap";
import DiseaseIntelligence from "../components/ai/DiseaseIntelligence";
import ComputerVisionLab from "../components/ai/ComputerVisionLab";
import YieldForecastCenter from "../components/ai/YieldForecastCenter";
import ClimateEngine from "../components/ai/ClimateEngine";
import AutonomousIrrigation from "../components/ai/AutonomousIrrigation";
import WorkforceIntelligence from "../components/ai/WorkforceIntelligence";
import FinancialIntelligence from "../components/ai/FinancialIntelligence";
import DynamicPricing from "../components/ai/DynamicPricing";
import AnomalyDetection from "../components/ai/AnomalyDetection";
import ActionPriority from "../components/ai/ActionPriority";
import ExecutiveInsights from "../components/ai/ExecutiveInsights";
import ModelObservability from "../components/ai/ModelObservability";

export default function AIAnalysis({ user }: { user: UserProfile }) {
  useEffect(() => {
    window.scrollTo(0, 0);
  }, []);

  return (
    <div className="min-h-screen bg-[#050505] pb-24 text-zinc-200 selection:bg-emerald-500/30">
      <div className="fixed inset-0 pointer-events-none">
        {/* Neural Network / Data flowing background effect */}
        <div className="absolute inset-0 bg-[radial-gradient(circle_at_top_left,_rgba(16,185,129,0.05),_transparent_40%),radial-gradient(circle_at_bottom_right,_rgba(14,165,233,0.03),_transparent_40%)]" />
        <div className="absolute inset-0 bg-[linear-gradient(to_right,#ffffff02_1px,transparent_1px),linear-gradient(to_bottom,#ffffff02_1px,transparent_1px)] bg-[size:64px_64px]" />
      </div>

      <div className="relative mx-auto max-w-[1400px] space-y-8 px-4 pt-8 sm:px-6 lg:px-8">
        
        {/* 1. AI Command Center Hero */}
        <AiCommandHero />

        {/* 2. AI Copilot Command Bar */}
        <AiCopilotBar />

        {/* 3. Digital Twin & 4. Disease */}
        <div className="grid grid-cols-1 gap-8 xl:grid-cols-2">
          <DigitalTwinMap />
          <DiseaseIntelligence />
        </div>

        {/* 5. Computer Vision Lab */}
        <ComputerVisionLab />

        {/* 6. Yield Forecast Center & 7. Climate */}
        <div className="grid grid-cols-1 gap-8 xl:grid-cols-[1.5fr_1fr]">
          <YieldForecastCenter />
          <ClimateEngine />
        </div>

        {/* 8. Autonomous Irrigation & 9. Workforce */}
        <div className="grid grid-cols-1 gap-8 xl:grid-cols-2">
          <AutonomousIrrigation />
          <WorkforceIntelligence />
        </div>

        {/* 10. Financial Intelligence */}
        <FinancialIntelligence />

        {/* 11. Dynamic Pricing & 12. Anomaly Detection */}
        <div className="grid grid-cols-1 gap-8 xl:grid-cols-[1fr_1.2fr]">
          <DynamicPricing />
          <AnomalyDetection />
        </div>

        {/* 13. Action Priority & 14. Executive Insights */}
        <div className="grid grid-cols-1 gap-8 xl:grid-cols-[1fr_1fr]">
          <ActionPriority />
          <ExecutiveInsights />
        </div>

        {/* 15. Model Observability Center */}
        <ModelObservability />

      </div>
    </div>
  );
}
