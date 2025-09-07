"""
Mortality models for deer population simulation.
Handles various causes of death including hunting, disease, predation, and natural causes.
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import logging


class MortalityCause(Enum):
    """Types of mortality causes"""
    NATURAL = "natural"
    HUNTING = "hunting"  
    VEHICLE = "vehicle_collision"
    PREDATION = "predation"
    DISEASE = "disease"
    STARVATION = "starvation"
    WINTER_KILL = "winter_kill"


@dataclass
class MortalityRates:
    """Age and sex-specific mortality rates"""
    juvenile_male: float = 0.25     # Annual mortality for juvenile males
    juvenile_female: float = 0.20   # Annual mortality for juvenile females
    adult_male: float = 0.15        # Annual mortality for adult males
    adult_female: float = 0.12      # Annual mortality for adult females
    senior_male: float = 0.30       # Annual mortality for senior males (>6 years)
    senior_female: float = 0.25     # Annual mortality for senior females (>6 years)


class MortalityManager:
    """
    Manages mortality calculations and application to deer populations
    """
    
    def __init__(self, hunting_pressure: float = 0.1, disease_probability: float = 0.02,
                 predation_rate: float = 0.03, vehicle_mortality: float = 0.05):
        self.hunting_pressure = hunting_pressure
        self.disease_probability = disease_probability
        self.predation_rate = predation_rate
        self.vehicle_mortality = vehicle_mortality
        
        # Base mortality rates
        self.base_rates = MortalityRates()
        
        # Seasonal multipliers (winter higher mortality)
        self.seasonal_multipliers = {
            'spring': 0.8,   # Lower mortality in spring
            'summer': 0.7,   # Lowest mortality in summer
            'fall': 1.0,     # Average mortality in fall
            'winter': 1.5    # Higher mortality in winter
        }
        
        # Track mortality statistics
        self.mortality_stats = {cause.value: 0 for cause in MortalityCause}
        self.logger = logging.getLogger(__name__)
    
    def apply_mortality(self, population, habitat_stress: float = 0.0, 
                       season: str = 'summer', time_delta_months: int = 1) -> Dict:
        """
        Apply mortality to population and return statistics
        
        Args:
            population: PopulationManager instance
            habitat_stress: Level of habitat stress (0.0-1.0)
            season: Current season ('spring', 'summer', 'fall', 'winter')
            time_delta_months: Time step in months
        
        Returns:
            Dictionary with mortality statistics
        """
        # Reset stats for this time step
        step_mortality = {cause.value: 0 for cause in MortalityCause}
        
        # Get current population state
        pop_state = population.get_state_summary()
        initial_count = pop_state['total_population']
        
        if initial_count == 0:
            return step_mortality
        
        # Calculate time-adjusted rates (convert annual to monthly)
        time_factor = time_delta_months / 12.0
        seasonal_factor = self.seasonal_multipliers.get(season, 1.0)
        
        # Apply different mortality causes
        step_mortality['natural'] = self._apply_natural_mortality(
            population, time_factor, seasonal_factor, habitat_stress
        )
        
        step_mortality['hunting'] = self._apply_hunting_mortality(
            population, time_factor, season
        )
        
        step_mortality['disease'] = self._apply_disease_mortality(
            population, time_factor, habitat_stress
        )
        
        step_mortality['predation'] = self._apply_predation_mortality(
            population, time_factor
        )
        
        step_mortality['vehicle_collision'] = self._apply_vehicle_mortality(
            population, time_factor
        )
        
        step_mortality['starvation'] = self._apply_starvation_mortality(
            population, habitat_stress, time_factor
        )
        
        # Update cumulative statistics
        for cause, count in step_mortality.items():
            self.mortality_stats[cause] += count
        
        return step_mortality
    
    def _apply_natural_mortality(self, population, time_factor: float, 
                                seasonal_factor: float, habitat_stress: float) -> int:
        """Apply age and sex-specific natural mortality"""
        deaths = 0
        
        # Get population by age/sex groups
        pop_groups = population.get_demographic_breakdown()
        
        # Apply mortality to each group
        for group_name, individuals in pop_groups.items():
            if not individuals:
                continue
                
            # Determine base mortality rate for this group
            base_rate = self._get_base_mortality_rate(group_name)
            
            # Adjust for time, season, and habitat stress
            adjusted_rate = (base_rate * time_factor * seasonal_factor * 
                           (1 + habitat_stress * 0.5))
            
            # Cap at reasonable maximum
            adjusted_rate = min(adjusted_rate, 0.8)
            
            # Apply mortality using binomial distribution
            group_deaths = np.random.binomial(len(individuals), adjusted_rate)
            
            # Remove individuals from population
            if group_deaths > 0:
                population.remove_individuals(individuals[:group_deaths])
                deaths += group_deaths
        
        return deaths
    
    def _apply_hunting_mortality(self, population, time_factor: float, season: str) -> int:
        """Apply hunting mortality - seasonal and selective"""
        if season not in ['fall', 'winter']:  # Hunting seasons
            return 0
        
        total_population = population.get_state_summary()['total_population']
        if total_population == 0:
            return 0
        
        # Calculate hunting mortality
        hunting_rate = self.hunting_pressure * time_factor
        
        # Hunters typically target adult males more
        male_bias = 1.5  # Males 1.5x more likely to be hunted
        
        # Get adult individuals
        adults = population.get_adults()
        if not adults:
            return 0
        
        deaths = 0
        for individual in adults:
            # Apply sex bias to hunting probability
            hunt_prob = hunting_rate
            if individual.sex == 'male':
                hunt_prob *= male_bias
            
            if np.random.random() < hunt_prob:
                population.remove_individual(individual)
                deaths += 1
        
        return deaths
    
    def _apply_disease_mortality(self, population, time_factor: float, 
                                habitat_stress: float) -> int:
        """Apply disease mortality - increases with density and stress"""
        total_pop = population.get_state_summary()['total_population']
        if total_pop == 0:
            return 0
        
        # Disease probability increases with population density and habitat stress
        carrying_capacity = getattr(population, 'carrying_capacity', total_pop)
        density_factor = total_pop / max(carrying_capacity, 1)
        
        # Adjust disease probability
        adjusted_disease_prob = (self.disease_probability * time_factor * 
                               (1 + density_factor * 0.3 + habitat_stress * 0.4))
        
        # Apply to population
        deaths = np.random.binomial(total_pop, min(adjusted_disease_prob, 0.5))
        
        if deaths > 0:
            # Remove random individuals
            all_individuals = population.get_all_individuals()
            victims = np.random.choice(all_individuals, size=deaths, replace=False)
            for victim in victims:
                population.remove_individual(victim)
        
        return deaths
    
    def _apply_predation_mortality(self, population, time_factor: float) -> int:
        """Apply predation mortality - affects juveniles more"""
        juveniles = population.get_juveniles()
        if not juveniles:
            return 0
        
        # Predation affects juveniles disproportionately
        predation_rate = self.predation_rate * time_factor * 2.0  # 2x rate for juveniles
        
        deaths = np.random.binomial(len(juveniles), min(predation_rate, 0.3))
        
        if deaths > 0:
            victims = np.random.choice(juveniles, size=deaths, replace=False)
            for victim in victims:
                population.remove_individual(victim)
        
        return deaths
    
    def _apply_vehicle_mortality(self, population, time_factor: float) -> int:
        """Apply vehicle collision mortality"""
        total_pop = population.get_state_summary()['total_population']
        if total_pop == 0:
            return 0
        
        # Vehicle mortality is relatively constant
        vehicle_rate = self.vehicle_mortality * time_factor
        
        deaths = np.random.binomial(total_pop, min(vehicle_rate, 0.2))
        
        if deaths > 0:
            all_individuals = population.get_all_individuals()
            victims = np.random.choice(all_individuals, size=deaths, replace=False)
            for victim in victims:
                population.remove_individual(victim)
        
        return deaths
    
    def _apply_starvation_mortality(self, population, habitat_stress: float, 
                                   time_factor: float) -> int:
        """Apply starvation mortality during resource scarcity"""
        if habitat_stress < 0.3:  # No starvation if habitat stress is low
            return 0
        
        total_pop = population.get_state_summary()['total_population']
        if total_pop == 0:
            return 0
        
        # Starvation rate increases exponentially with habitat stress
        starvation_rate = (habitat_stress - 0.3) ** 2 * time_factor * 0.5
        
        deaths = np.random.binomial(total_pop, min(starvation_rate, 0.4))
        
        if deaths > 0:
            # Starvation affects weak individuals more (juveniles and seniors)
            vulnerable = population.get_juveniles() + population.get_seniors()
            
            if len(vulnerable) >= deaths:
                victims = np.random.choice(vulnerable, size=deaths, replace=False)
            else:
                # If not enough vulnerable individuals, take from general population
                remaining_deaths = deaths - len(vulnerable)
                victims = list(vulnerable)
                if remaining_deaths > 0:
                    others = [ind for ind in population.get_all_individuals() 
                             if ind not in vulnerable]
                    if others:
                        additional_victims = np.random.choice(
                            others, size=min(remaining_deaths, len(others)), replace=False
                        )
                        victims.extend(additional_victims)
            
            for victim in victims:
                population.remove_individual(victim)
        
        return deaths
    
    def _get_base_mortality_rate(self, group_name: str) -> float:
        """Get base mortality rate for demographic group"""
        group_rates = {
            'juvenile_male': self.base_rates.juvenile_male,
            'juvenile_female': self.base_rates.juvenile_female,
            'adult_male': self.base_rates.adult_male,
            'adult_female': self.base_rates.adult_female,
            'senior_male': self.base_rates.senior_male,
            'senior_female': self.base_rates.senior_female
        }
        
        return group_rates.get(group_name, self.base_rates.adult_male)
    
    def get_state_summary(self) -> Dict:
        """Get current mortality statistics"""
        total_deaths = sum(self.mortality_stats.values())
        
        summary = {
            'total_deaths': total_deaths,
            'deaths_by_cause': self.mortality_stats.copy()
        }
        
        # Calculate percentages if there have been deaths
        if total_deaths > 0:
            summary['cause_percentages'] = {
                cause: (count / total_deaths) * 100 
                for cause, count in self.mortality_stats.items()
            }
        else:
            summary['cause_percentages'] = {cause: 0.0 for cause in self.mortality_stats}
        
        return summary
    
    def reset_statistics(self):
        """Reset mortality statistics"""
        self.mortality_stats = {cause.value: 0 for cause in MortalityCause}
    
    def set_hunting_pressure(self, pressure: float):
        """Update hunting pressure (0.0 to 1.0)"""
        self.hunting_pressure = max(0.0, min(1.0, pressure))
    
    def set_disease_probability(self, probability: float):
        """Update disease probability (0.0 to 1.0)"""
        self.disease_probability = max(0.0, min(1.0, probability))
    
    def simulate_catastrophic_event(self, population, severity: float = 0.5) -> int:
        """
        Simulate a catastrophic event (severe winter, disease outbreak, etc.)
        
        Args:
            population: PopulationManager instance
            severity: Event severity (0.0 to 1.0)
        
        Returns:
            Number of deaths from the event
        """
        total_pop = population.get_state_summary()['total_population']
        if total_pop == 0:
            return 0
        
        # Catastrophic mortality rate based on severity
        mortality_rate = severity * 0.7  # Up to 70% mortality for maximum severity
        
        deaths = np.random.binomial(total_pop, mortality_rate)
        
        if deaths > 0:
            # Random selection of victims
            all_individuals = population.get_all_individuals()
            victims = np.random.choice(all_individuals, size=deaths, replace=False)
            
            for victim in victims:
                population.remove_individual(victim)
            
            self.mortality_stats['natural'] += deaths
            self.logger.warning(f"Catastrophic event caused {deaths} deaths (severity: {severity})")
        
        return deaths
