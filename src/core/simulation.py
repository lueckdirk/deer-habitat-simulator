"""
Main simulation orchestrator for deer habitat population modeling.
Coordinates population dynamics, habitat interactions, and mortality.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import logging
from datetime import datetime, timedelta

from .population import PopulationManager
from .habitat import HabitatManager  
from .genetics import GeneticManager
from .mortality import MortalityManager


@dataclass
class SimulationConfig:
    """Configuration parameters for simulation run"""
    start_year: int = 2024
    end_year: int = 2034
    time_step_months: int = 1
    initial_population: int = 100
    carrying_capacity_multiplier: float = 1.0
    hunting_pressure: float = 0.1
    disease_probability: float = 0.02
    habitat_degradation_rate: float = 0.001
    genetic_diversity_threshold: float = 0.7
    output_frequency: int = 12  # months
    random_seed: Optional[int] = None


class SimulationResults:
    """Container for simulation output data"""
    
    def __init__(self):
        self.population_history = []
        self.habitat_history = []
        self.genetic_history = []
        self.mortality_history = []
        self.timestamps = []
        self.summary_stats = {}
    
    def add_timestep(self, timestamp: datetime, pop_data: Dict, 
                    habitat_data: Dict, genetic_data: Dict, mortality_data: Dict):
        """Add data for a single time step"""
        self.timestamps.append(timestamp)
        self.population_history.append(pop_data.copy())
        self.habitat_history.append(habitat_data.copy())
        self.genetic_history.append(genetic_data.copy())
        self.mortality_history.append(mortality_data.copy())
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert results to pandas DataFrame for analysis"""
        data = []
        for i, timestamp in enumerate(self.timestamps):
            row = {'timestamp': timestamp}
            row.update(self.population_history[i])
            row.update(self.habitat_history[i])
            row.update(self.genetic_history[i])
            row.update(self.mortality_history[i])
            data.append(row)
        return pd.DataFrame(data)


class SimulationEngine:
    """
    Main simulation engine that orchestrates all components
    """
    
    def __init__(self, config: SimulationConfig, habitat_data: Optional[Dict] = None):
        self.config = config
        self.results = SimulationResults()
        self.current_time = datetime(config.start_year, 1, 1)
        self.end_time = datetime(config.end_year, 12, 31)
        
        # Initialize random seed for reproducibility
        if config.random_seed:
            np.random.seed(config.random_seed)
        
        # Initialize component managers
        self.population_manager = PopulationManager(
            initial_size=config.initial_population
        )
        
        self.habitat_manager = HabitatManager(
            habitat_data=habitat_data,
            carrying_capacity_multiplier=config.carrying_capacity_multiplier
        )
        
        self.genetic_manager = GeneticManager(
            diversity_threshold=config.genetic_diversity_threshold
        )
        
        self.mortality_manager = MortalityManager(
            hunting_pressure=config.hunting_pressure,
            disease_probability=config.disease_probability
        )
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        
    def run(self) -> SimulationResults:
        """
        Execute the full simulation
        """
        self.logger.info(f"Starting simulation: {self.config.start_year} to {self.config.end_year}")
        
        # Initialize first time step
        self._record_current_state()
        
        while self.current_time < self.end_time:
            self._advance_timestep()
            
            # Record state at specified intervals
            if self._should_record_state():
                self._record_current_state()
        
        # Calculate summary statistics
        self._calculate_summary_stats()
        
        self.logger.info("Simulation completed successfully")
        return self.results
    
    def _advance_timestep(self):
        """
        Advance simulation by one time step
        """
        # 1. Update habitat conditions
        habitat_state = self.habitat_manager.update_habitat(
            time_delta_months=self.config.time_step_months,
            degradation_rate=self.config.habitat_degradation_rate
        )
        
        # 2. Calculate carrying capacity based on current habitat
        carrying_capacity = self.habitat_manager.get_carrying_capacity()
        
        # 3. Update population demographics (births, aging)
        pop_state = self.population_manager.update_demographics(
            carrying_capacity=carrying_capacity,
            time_delta_months=self.config.time_step_months
        )
        
        # 4. Apply mortality factors
        mortality_data = self.mortality_manager.apply_mortality(
            population=self.population_manager,
            habitat_stress=habitat_state.get('stress_level', 0.0)
        )
        
        # 5. Update genetic diversity
        genetic_state = self.genetic_manager.update_genetics(
            population=self.population_manager
        )
        
        # 6. Check for population crashes or extinctions
        if pop_state['total_population'] == 0:
            self.logger.warning(f"Population extinct at {self.current_time}")
            break
        
        # 7. Advance time
        self.current_time += timedelta(days=30 * self.config.time_step_months)
    
    def _should_record_state(self) -> bool:
        """Determine if current state should be recorded"""
        months_elapsed = ((self.current_time.year - self.config.start_year) * 12 + 
                         self.current_time.month - 1)
        return months_elapsed % self.config.output_frequency == 0
    
    def _record_current_state(self):
        """Record current state of all simulation components"""
        pop_data = self.population_manager.get_state_summary()
        habitat_data = self.habitat_manager.get_state_summary()
        genetic_data = self.genetic_manager.get_state_summary()
        mortality_data = self.mortality_manager.get_state_summary()
        
        self.results.add_timestep(
            timestamp=self.current_time,
            pop_data=pop_data,
            habitat_data=habitat_data,
            genetic_data=genetic_data,
            mortality_data=mortality_data
        )
    
    def _calculate_summary_stats(self):
        """Calculate summary statistics for the simulation run"""
        df = self.results.to_dataframe()
        
        if len(df) == 0:
            return
        
        self.results.summary_stats = {
            'initial_population': df.iloc[0]['total_population'],
            'final_population': df.iloc[-1]['total_population'],
            'max_population': df['total_population'].max(),
            'min_population': df['total_population'].min(),
            'average_population': df['total_population'].mean(),
            'population_growth_rate': self._calculate_growth_rate(df),
            'extinction_risk': self._assess_extinction_risk(df),
            'genetic_diversity_trend': self._calculate_diversity_trend(df),
            'habitat_quality_trend': self._calculate_habitat_trend(df)
        }
    
    def _calculate_growth_rate(self, df: pd.DataFrame) -> float:
        """Calculate overall population growth rate"""
        if len(df) < 2:
            return 0.0
        
        initial = df.iloc[0]['total_population']
        final = df.iloc[-1]['total_population']
        years = len(df) / (12 / self.config.output_frequency)
        
        if initial == 0:
            return 0.0
        
        return (final / initial) ** (1 / years) - 1
    
    def _assess_extinction_risk(self, df: pd.DataFrame) -> str:
        """Assess extinction risk based on population trends"""
        min_pop = df['total_population'].min()
        final_pop = df.iloc[-1]['total_population']
        declining_periods = (df['total_population'].diff() < 0).sum()
        
        if final_pop == 0:
            return "Extinct"
        elif min_pop < 10:
            return "Critical"
        elif min_pop < 50 or declining_periods > len(df) * 0.7:
            return "High"
        elif min_pop < 100:
            return "Medium"
        else:
            return "Low"
    
    def _calculate_diversity_trend(self, df: pd.DataFrame) -> float:
        """Calculate trend in genetic diversity"""
        if 'genetic_diversity' not in df.columns or len(df) < 2:
            return 0.0
        
        return df['genetic_diversity'].iloc[-1] - df['genetic_diversity'].iloc[0]
    
    def _calculate_habitat_trend(self, df: pd.DataFrame) -> float:
        """Calculate trend in habitat quality"""
        if 'habitat_quality' not in df.columns or len(df) < 2:
            return 0.0
        
        return df['habitat_quality'].iloc[-1] - df['habitat_quality'].iloc[0]

    def run_scenario_comparison(self, scenarios: List[Dict]) -> Dict[str, SimulationResults]:
        """
        Run multiple scenarios for comparison
        """
        scenario_results = {}
        
        for i, scenario_params in enumerate(scenarios):
            self.logger.info(f"Running scenario {i+1}/{len(scenarios)}")
            
            # Create new config with scenario modifications
            scenario_config = SimulationConfig(**{
                **self.config.__dict__,
                **scenario_params
            })
            
            # Run scenario
            scenario_engine = SimulationEngine(scenario_config)
            scenario_results[f"scenario_{i+1}"] = scenario_engine.run()
        
        return scenario_results


# Utility function for quick simulation runs
def run_simulation(years: int = 10, initial_population: int = 100, 
                  habitat_data: Optional[Dict] = None, **kwargs) -> SimulationResults:
    """
    Convenience function to run a basic simulation
    """
    config = SimulationConfig(
        end_year=2024 + years,
        initial_population=initial_population,
        **kwargs
    )
    
    engine = SimulationEngine(config, habitat_data)
    return engine.run()
