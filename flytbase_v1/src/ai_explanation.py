"""
AI-powered conflict explanation generator.
Uses LLM to generate natural language explanations and recommendations.
"""

import os
from typing import List, Optional
from dataclasses import dataclass
from datetime import datetime

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

from .models import Conflict, DeconflictionResult, DroneMission


@dataclass
class ConflictContext:
    """Context information for conflict explanation."""
    primary_mission: DroneMission
    conflicts: List[Conflict]
    airspace_description: str = ""
    weather_conditions: str = "Normal"
    traffic_density: str = "Medium"


class AIExplanationGenerator:
    """
    Generates AI-powered explanations for deconfliction results.
    Falls back to template-based explanations if OpenAI is not available.
    """
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gpt-4"):
        """
        Initialize the explanation generator.
        
        Args:
            api_key: OpenAI API key (defaults to OPENAI_API_KEY env var)
            model: OpenAI model to use
        """
        self.model = model
        self.client = None
        
        if OPENAI_AVAILABLE:
            api_key = api_key or os.getenv("OPENAI_API_KEY")
            if api_key:
                self.client = OpenAI(api_key=api_key)
    
    def generate_explanation(
        self,
        result: DeconflictionResult,
        primary_mission: DroneMission,
        use_ai: bool = True
    ) -> str:
        """
        Generate a comprehensive explanation of deconfliction results.
        
        Args:
            result: Deconfliction result
            primary_mission: The mission that was checked
            use_ai: Whether to use AI generation (if available)
        
        Returns:
            Natural language explanation
        """
        if use_ai and self.client is not None:
            try:
                return self._generate_ai_explanation(result, primary_mission)
            except Exception as e:
                print(f"AI explanation failed: {e}, falling back to template")
        
        return self._generate_template_explanation(result, primary_mission)
    
    def _generate_ai_explanation(
        self,
        result: DeconflictionResult,
        primary_mission: DroneMission
    ) -> str:
        """Generate explanation using OpenAI API."""
        
        # Build prompt
        prompt = self._build_prompt(result, primary_mission)
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an expert air traffic controller and UAV safety specialist. "
                        "Provide clear, actionable explanations of drone mission conflicts. "
                        "Be concise but thorough. Focus on safety-critical information."
                    )
                },
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=500
        )
        
        return response.choices[0].message.content
    
    def _build_prompt(
        self,
        result: DeconflictionResult,
        primary_mission: DroneMission
    ) -> str:
        """Build the prompt for AI explanation."""
        
        lines = [
            "Analyze the following UAV mission deconfliction result:",
            "",
            f"Primary Mission: {primary_mission.drone_id}",
            f"Time Window: {primary_mission.time_window}",
            f"Number of Waypoints: {len(primary_mission.waypoints)}",
            f"Safety Buffer: {primary_mission.safety_buffer}m",
            f"Priority: {primary_mission.priority}",
            "",
            f"Mission Safety Status: {'SAFE' if result.is_safe else 'UNSAFE'}",
            f"Total Conflicts Detected: {len(result.conflicts)}",
        ]
        
        if result.conflicts:
            lines.append("\nConflict Details:")
            for i, conflict in enumerate(result.conflicts, 1):
                lines.append(
                    f"{i}. {conflict.primary_drone_id} vs {conflict.conflicting_drone_id}\n"
                    f"   - Severity: {conflict.severity}\n"
                    f"   - Distance: {conflict.distance:.2f}m (required: {conflict.required_separation}m)\n"
                    f"   - Location: ({conflict.location[0]:.1f}, {conflict.location[1]:.1f}, {conflict.location[2]:.1f})\n"
                    f"   - Time: {conflict.time.strftime('%H:%M:%S')}"
                )
        
        if result.recommendations:
            lines.append("\nSystem Recommendations:")
            for rec in result.recommendations:
                lines.append(f"- {rec}")
        
        lines.append("\nPlease provide:")
        lines.append("1. A summary of the safety assessment")
        lines.append("2. Detailed explanation of each conflict")
        lines.append("3. Prioritized actionable recommendations")
        lines.append("4. Risk assessment for proceeding with the mission")
        
        return "\n".join(lines)
    
    def _generate_template_explanation(
        self,
        result: DeconflictionResult,
        primary_mission: DroneMission
    ) -> str:
        """Generate template-based explanation (fallback)."""
        
        lines = [
            "=" * 60,
            "UAV MISSION DECONFLICTION REPORT",
            "=" * 60,
            "",
            f"Mission ID: {primary_mission.drone_id}",
            f"Assessment Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"Mission Time Window: {primary_mission.time_window}",
            "",
            "-" * 60,
            "SAFETY ASSESSMENT",
            "-" * 60,
        ]
        
        if result.is_safe:
            lines.extend([
                "✓ STATUS: SAFE TO PROCEED",
                "",
                "No conflicts detected between the primary mission and",
                "other scheduled flights in the shared airspace.",
            ])
        else:
            critical = sum(1 for c in result.conflicts if c.severity == "CRITICAL")
            high = sum(1 for c in result.conflicts if c.severity == "HIGH")
            medium = sum(1 for c in result.conflicts if c.severity == "MEDIUM")
            
            lines.extend([
                "✗ STATUS: CONFLICTS DETECTED - MISSION NOT APPROVED",
                "",
                f"Conflict Summary:",
                f"  - Critical: {critical}",
                f"  - High: {high}",
                f"  - Medium: {medium}",
                f"  - Total: {len(result.conflicts)}",
            ])
        
        if result.conflicts:
            lines.extend([
                "",
                "-" * 60,
                "DETAILED CONFLICT ANALYSIS",
                "-" * 60,
            ])
            
            for i, conflict in enumerate(result.conflicts, 1):
                lines.extend([
                    "",
                    f"Conflict #{i}:",
                    f"  Involved Drones: {conflict.primary_drone_id} ↔ {conflict.conflicting_drone_id}",
                    f"  Severity Level: {conflict.severity}",
                    f"  Separation Violation: {conflict.separation_violation():.2f}m",
                    f"  Actual Distance: {conflict.distance:.2f}m",
                    f"  Required Separation: {conflict.required_separation:.2f}m",
                    f"  Location: ({conflict.location[0]:.1f}, {conflict.location[1]:.1f}, {conflict.location[2]:.1f})",
                    f"  Time: {conflict.time.strftime('%H:%M:%S')}",
                ])
                
                # Add specific guidance based on severity
                if conflict.severity == "CRITICAL":
                    lines.append(
                        "  ⚠ CRITICAL: Immediate collision risk. Mission must be delayed or rerouted."
                    )
                elif conflict.severity == "HIGH":
                    lines.append(
                        "  ⚠ HIGH: Significant safety risk. Recommend delaying mission by 30-60 seconds."
                    )
                elif conflict.severity == "MEDIUM":
                    lines.append(
                        "  ⚠ MEDIUM: Moderate separation issue. Monitor closely if proceeding."
                    )
        
        if result.recommendations:
            lines.extend([
                "",
                "-" * 60,
                "RECOMMENDATIONS",
                "-" * 60,
            ])
            
            for i, rec in enumerate(result.recommendations, 1):
                lines.append(f"{i}. {rec}")
        
        # Add risk assessment
        lines.extend([
            "",
            "-" * 60,
            "RISK ASSESSMENT",
            "-" * 60,
        ])
        
        if result.is_safe:
            lines.append("Risk Level: LOW - No identified conflicts")
        elif any(c.severity == "CRITICAL" for c in result.conflicts):
            lines.append("Risk Level: EXTREME - Critical conflicts present. DO NOT PROCEED.")
        elif any(c.severity == "HIGH" for c in result.conflicts):
            lines.append("Risk Level: HIGH - Significant conflicts detected. Major adjustments required.")
        else:
            lines.append("Risk Level: MODERATE - Minor conflicts present. Minor adjustments recommended.")
        
        lines.extend([
            "",
            "=" * 60,
            "END OF REPORT",
            "=" * 60,
        ])
        
        return "\n".join(lines)
    
    def generate_mission_summary(self, mission: DroneMission) -> str:
        """Generate a summary of a drone mission."""
        
        lines = [
            f"Mission Summary for {mission.drone_id}:",
            f"  - Waypoints: {len(mission.waypoints)}",
            f"  - Total Distance: {mission.total_distance():.2f}m",
            f"  - Estimated Duration: {mission.estimated_duration()}",
            f"  - Time Window: {mission.time_window}",
            f"  - Safety Buffer: {mission.safety_buffer}m",
            f"  - Priority: {mission.priority}",
        ]
        
        return "\n".join(lines)
    
    def suggest_resolution(
        self,
        conflict: Conflict,
        primary_mission: DroneMission
    ) -> List[str]:
        """Suggest possible resolutions for a conflict."""
        
        suggestions = []
        
        # Time-based suggestions
        if conflict.severity in ["CRITICAL", "HIGH"]:
            delay_seconds = int(conflict.required_separation - conflict.distance) * 2
            suggestions.append(
                f"Delay mission start by {delay_seconds} seconds to avoid temporal overlap"
            )
        
        # Spatial suggestions
        if conflict.location is not None:
            suggestions.append(
                f"Consider altitude adjustment near ({conflict.location[0]:.1f}, "
                f"{conflict.location[1]:.1f}) to increase vertical separation"
            )
        
        # Speed adjustment
        suggestions.append(
            "Adjust flight speed to change arrival time at conflict point"
        )
        
        # Route modification
        if conflict.severity == "CRITICAL":
            suggestions.append(
                "Consider rerouting around the conflict zone entirely"
            )
        
        return suggestions
