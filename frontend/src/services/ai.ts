import { supabase } from '../lib/supabase';
import aiBrainApi, { aiBrainEndpoints } from './aiBrainApi';
import { Plant, AIAnalysis } from '../types';

/**
 * Gathers nursery-wide context for the AI.
 */
export async function getNurseryContext(nurseryId: string) {
  try {
    const { data: zones } = await supabase
      .from('zones')
      .select('*')
      .eq('nursery_id', nurseryId);

    const { data: plants } = await supabase
      .from('plants')
      .select('*')
      .eq('nursery_id', nurseryId)
      .limit(10); // Get a sample for average stats

    if (!zones || !plants) return null;

    const avgAge = plants.reduce((acc, p) => {
      if (p.age_days) return acc + p.age_days;
      const planted = new Date(p.planted_date).getTime();
      const now = new Date().getTime();
      return acc + (now - planted) / (1000 * 60 * 60 * 24);
    }, 0) / (plants.length || 1);

    const mainZone = zones[0] as any;

    return {
      averageAgeDays: Math.round(avgAge),
      climateZone: mainZone?.climate_zone || 'hot_dry',
      soilType: mainZone?.soil_type || 'loamy',
      totalPlants: plants.length,
      recentActivity: "Nursery is active with regular monitoring."
    };
  } catch (error) {
    console.error('Error gathering context:', error);
    return null;
  }
}

/**
 * Runs a comprehensive AI analysis for a specific plant based on its current data.
 */
export async function runAIAnalysis(plant: Plant, userId: string, context?: any): Promise<AIAnalysis | null> {
  try {
    // Construct a detailed prompt for the AI model
    const prompt = `
      System: You are an expert agronomist specializing in walnut cultivation.
      Task: Analyze the following plant data and provide a structured health assessment.
      
      Plant Details:
      - Variety: ${plant.varietyName || 'Unknown'}
      - Growth Stage: ${plant.stage}
      - Current Health Status: ${plant.health}
      - Age: ${plant.ageDays || 'N/A'} days
      - Size: ${plant.treeSize || 'N/A'}
      - Growth Rate: ${plant.growthRate || 'N/A'}
      
      Nursery Context:
      - Climate Zone: ${context?.climateZone || 'N/A'}
      - Soil Type: ${context?.soilType || 'N/A'}
      
      Environmental Data:
      - Temperature: ${plant.liveTemperature ?? 'N/A'}°C
      - Humidity: ${plant.humidity ?? 'N/A'}%
      - Soil Moisture: ${plant.soilMoisture ?? 'N/A'}%
      
      Additional Notes: ${plant.notes || 'None'}
      
      Please provide your analysis in the following JSON format:
      {
        "healthStatus": "Healthy" | "Warning" | "Critical",
        "detectedIssues": "Brief description of any issues found",
        "recommendations": "Actionable advice for the grower"
      }
      
      Response should be valid JSON only.
    `;

    let rawText = '';
    let parsed: { healthStatus: 'Healthy' | 'Warning' | 'Critical'; detectedIssues: string; recommendations: string };
    try {
      const growthRes = await aiBrainApi.get(`/ai/analyze/plant/${plant.id}`);
      const gData = growthRes.data || {};
      rawText = JSON.stringify(gData);
      const status = gData.growth_status;
      parsed = {
        healthStatus: status === 'stunted' ? 'Critical' : status === 'below_average' ? 'Warning' : 'Healthy',
        detectedIssues: Array.isArray(gData.likely_causes) && gData.likely_causes.length > 0
          ? gData.likely_causes.join('; ')
          : 'None detected',
        recommendations: Array.isArray(gData.recommendations) && gData.recommendations.length > 0
          ? gData.recommendations.join('; ')
          : 'Continue standard care protocol',
      };
    } catch {
      const chatRes = await aiBrainEndpoints.chat(prompt);
      const answer = chatRes?.data?.response?.answer || JSON.stringify(chatRes?.data || {});
      rawText = answer;
      parsed = {
        healthStatus: answer.toLowerCase().includes('critical')
          ? 'Critical'
          : answer.toLowerCase().includes('warning') || answer.toLowerCase().includes('issue')
            ? 'Warning'
            : 'Healthy',
        detectedIssues: 'Assessed via PlantIQ Advisor',
        recommendations: answer,
      };
    }

    const analysisData = {
      plant_id: plant.id,
      nursery_id: plant.nurseryId,
      health_status: parsed.healthStatus || 'Warning',
      detected_issues: parsed.detectedIssues || 'None',
      recommendations: parsed.recommendations || 'No specific recommendations',
      environmental_data: {
        temp: plant.liveTemperature,
        humidity: plant.humidity,
        soil_moisture: plant.soilMoisture,
        timestamp: new Date().toISOString()
      },
      raw_response: rawText,
      performed_by: userId
    };

    const { data, error } = await supabase
      .from('ai_analyses')
      .insert(analysisData)
      .select()
      .single();

    if (error) throw error;

    return {
      id: data.id,
      plantId: data.plant_id,
      nurseryId: data.nursery_id,
      healthStatus: data.health_status,
      detectedIssues: data.detected_issues,
      recommendations: data.recommendations,
      environmentalData: data.environmental_data,
      rawResponse: data.raw_response,
      performedBy: data.performed_by,
      createdAt: data.created_at
    };
  } catch (error) {
    console.error('AI Analysis Error:', error);
    return null;
  }
}

/**
 * Gets a general chat response from the AI assistant.
 */
export async function getAIChatResponse(message: string, sessionId: string = 'default', context?: any): Promise<string> {
  try {
    let finalMessage = message;
    if (context) {
      finalMessage = `
        Context about the nursery:
        - Average Plant Age: ${context.averageAgeDays} days
        - Climate Zone: ${context.climateZone}
        - Soil Type: ${context.soilType}
        - Total Plants: ${context.totalPlants}
        - Recent Activity: ${context.recentActivity}
        
        User Query: ${message}
      `;
    }

    const response = await aiBrainEndpoints.chat(finalMessage);
    if (response.data?.response?.answer) return response.data.response.answer;
    if (typeof response.data?.response === 'string') return response.data.response;
    return JSON.stringify(response.data);
  } catch (error) {
    console.error('AI Chat Error:', error);
    return "I'm sorry, I'm having trouble connecting to my brain right now. Please try again later.";
  }
}

/**
 * Fetches the analysis history for a specific plant.
 */
export async function getPlantAnalysisHistory(plantId: string): Promise<AIAnalysis[]> {
  try {
    const { data, error } = await supabase
      .from('ai_analyses')
      .select('*')
      .eq('plant_id', plantId)
      .order('created_at', { ascending: false });

    if (error) throw error;

    return (data || []).map(item => ({
      id: item.id,
      plantId: item.plant_id,
      nurseryId: item.nursery_id,
      healthStatus: item.health_status,
      detectedIssues: item.detected_issues,
      recommendations: item.recommendations,
      environmentalData: item.environmental_data,
      rawResponse: item.raw_response,
      performedBy: item.performed_by,
      createdAt: item.created_at
    }));
  } catch (error) {
    console.error('Error fetching analysis history:', error);
    return [];
  }
}
