# src/core/population.py
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import logging

logger = logging.getLogger(__name__)

class AgeClass(Enum):
    FAWN = "fawn"
    YEARLING = "yearling"
    ADULT = "adult"
    SENIOR = "senior"

class Sex(Enum):
    MALE = "male"
    FEMALE = "female"

@dataclass
class Individual:
    """Represents a single deer individual with genetic traits"""
    id: str
    age: int
    sex: Sex
    body_weight: float
    antler_score: Optional[float] = None  # Only for males
    genetic_traits: Optional[Dict] = None
    birth_year: int = 0
    survival_score: float = 1.0
    
    @property
    def age_class(self) -> AgeClass:
        if self.age == 0:
            return AgeClass.FAWN
        elif self.age == 1:
            return AgeClass.YEARLING
        elif self.age <= 7:
            return AgeClass.ADULT
        else:
            return AgeClass.SENIOR
    
    @property
    def is_breeding_age(self) -> bool:
        return self.age >= 2 if self.sex == Sex.FEMALE else self.age >= 3

class PopulationMetrics:
    """Tracks population statistics over time"""
    def __init__(self):
        self.history = []
        self.genetic_diversity = []
    
    def record_year(self, year: int, population: List[Individual], 
                   habitat_quality: float = 1.0):
        """Record annual population metrics"""
        if not population:
            metrics = {
                'year': year,
                'total_population': 0,
                'males': 0,
                'females': 0,
                'fawns': 0,
                'yearlings': 0,
                'adults': 0,
                'seniors': 0,
                'sex_ratio': 0,
                'age_structure_diversity': 0,
                'avg_body_weight': 0,
                'habitat_quality': habitat_quality
            }
        else:
            age_classes = [ind.age_class.value for ind in population]
            sexes = [ind.sex.value for ind in population]
            
            metrics = {
                'year': year,
                'total_population': len(population),
                'males': sum(1 for s in sexes if s == 'male'),
                'females': sum(1 for s in sexes if s == 'female'),
                'fawns': sum(1 for ac in age_classes if ac == 'fawn'),
                'yearlings': sum(1 for ac in age_classes if ac == 'yearling'),
                'adults': sum(1 for ac in age_classes if ac == 'adult'),
                'seniors': sum(1 for ac in age_classes if ac == 'senior'),
                'sex_ratio': (sum(1 for s in sexes if s == 'male') / 
                            len(population)) if population else 0,
                'age_structure_diversity': self._calculate_diversity(age_classes),
                'avg_body_weight': np.mean([ind.body_weight for ind in population]),
                'habitat_quality': habitat_quality
            }
        
        self.history.append(metrics)
        return metrics
    
    def _calculate_diversity(self, categories: List[str]) -> float:
        """Calculate Shannon diversity index for age structure"""
        if not categories:
            return 0
        
        unique, counts = np.unique(categories, return_counts=True)
        proportions = counts / len(categories)
        return -np.sum(proportions * np.log(proportions + 1e-10))
    
    def to_dataframe(self) -> pd.DataFrame:
        """Convert history to pandas DataFrame for analysis"""
        return pd.DataFrame(self.history)

class DeerPopulation:
    """Main population management class"""
    
    def __init__(self, initial_size: int = 100, genetics_config: Dict = None):
        self.individuals = []
        self.metrics = PopulationMetrics()
        self.current_year = 0
        self.next_id = 1
        self.genetics_config = genetics_config or self._default_genetics_config()
        
        # Initialize population
        self._initialize_population(initial_size)
        logger.info(f"Initialized population with {initial_size} individuals")
    
    def _default_genetics_config(self) -> Dict:
        """Default genetic parameters"""
        return {
            'body_weight': {'mean': 68, 'sd': 12, 'heritability': 0.6},
            'antler_score': {'mean': 120, 'sd': 25, 'heritability': 0.5},
            'survival': {'mean': 1.0, 'sd': 0.2, 'heritability': 0.3},
            'mutation_rate': 0.001
        }
    
    def _initialize_population(self, size: int):
        """Create initial population with realistic age/sex structure"""
        for i in range(size):
            individual = self._create_individual(
                age=np.random.poisson(3),  # Exponential-like age distribution
                sex=Sex.MALE if np.random.random() < 0.5 else Sex.FEMALE
            )
            self.individuals.append(individual)
    
    def _create_individual(self, age: int = 0, sex: Sex = None, 
                          parent1: Individual = None, parent2: Individual = None) -> Individual:
        """Create new individual with genetic traits"""
        if sex is None:
            sex = Sex.MALE if np.random.random() < 0.5 else Sex.FEMALE
        
        # Generate genetic traits
        if parent1 and parent2:
            body_weight = self._inherit_trait('body_weight', parent1, parent2)
            survival_score = self._inherit_trait('survival', parent1, parent2)
        else:
            body_weight = np.random.normal(
                self.genetics_config['body_weight']['mean'],
                self.genetics_config['body_weight']['sd']
            )
            survival_score = np.random.normal(1.0, 0.2)
        
        # Antler score only for males
        antler_score = None
        if sex == Sex.MALE:
            if parent1 and parent2:
                antler_score = self._inherit_trait('antler_score', parent1, parent2)
            else:
                antler_score = np.random.normal(
                    self.genetics_config['antler_score']['mean'],
                    self.genetics_config['antler_score']['sd']
                )
        
        individual = Individual(
            id=f"deer_{self.next_id:06d}",
            age=max(0, age),
            sex=sex,
            body_weight=max(20, body_weight),  # Minimum weight constraint
            antler_score=antler_score,
            survival_score=max(0.1, min(2.0, survival_score)),  # Bounded survival
            birth_year=self.current_year - age
        )
        
        self.next_id += 1
        return individual
    
    def _inherit_trait(self, trait: str, parent1: Individual, parent2: Individual) -> float:
        """Implement genetic inheritance with heritability"""
        h2 = self.genetics_config[trait]['heritability']
        
        # Get parent values
        if trait == 'body_weight':
            parent_avg = (parent1.body_weight + parent2.body_weight) / 2
        elif trait == 'antler_score' and parent1.antler_score and parent2.antler_score:
            parent_avg = (parent1.antler_score + parent2.antler_score) / 2
        elif trait == 'survival':
            parent_avg = (parent1.survival_score + parent2.survival_score) / 2
        else:
            parent_avg = self.genetics_config[trait]['mean']
        
        # Heritability model: offspring = h2 * parent_deviation + environmental
        population_mean = self.genetics_config[trait]['mean']
        genetic_component = h2 * (parent_avg - population_mean)
        environmental_component = np.random.normal(0, 
            self.genetics_config[trait]['sd'] * np.sqrt(1 - h2))
        
        # Mutation
        if np.random.random() < self.genetics_config['mutation_rate']:
            environmental_component += np.random.normal(0, 
                self.genetics_config[trait]['sd'] * 0.1)
        
        return population_mean + genetic_component + environmental_component
    
    def age_population(self):
        """Age all individuals by one year"""
        for individual in self.individuals:
            individual.age += 1
        self.current_year += 1
        logger.debug(f"Aged population to year {self.current_year}")
    
    def apply_mortality(self, carrying_capacity: int, 
                       base_mortality_rate: float = 0.15,
                       density_dependent_strength: float = 1.5):
        """Apply stochastic mortality based on age, density, and individual traits"""
        if not self.individuals:
            return
        
        current_pop = len(self.individuals)
        density_factor = 1.0
        
        if current_pop > carrying_capacity:
            density_factor = 1 + density_dependent_strength * (
                (current_pop - carrying_capacity) / carrying_capacity
            )
        
        survivors = []
        deaths_by_cause = {'age': 0, 'density': 0, 'stochastic': 0}
        
        for individual in self.individuals:
            # Age-specific mortality
            age_mortality = base_mortality_rate
            if individual.age_class == AgeClass.FAWN:
                age_mortality *= 2.0
            elif individual.age_class == AgeClass.SENIOR:
                age_mortality *= 1.8
            
            # Apply density stress
            total_mortality = age_mortality * density_factor
            
            # Individual survival traits
            survival_modifier = individual.survival_score
            total_mortality /= survival_modifier
            
            # Mortality event
            if np.random.random() > total_mortality:
                survivors.append(individual)
            else:
                if individual.age >= 8:
                    deaths_by_cause['age'] += 1
                elif density_factor > 1.2:
                    deaths_by_cause['density'] += 1
                else:
                    deaths_by_cause['stochastic'] += 1
        
        deaths = len(self.individuals) - len(survivors)
        self.individuals = survivors
        
        logger.info(f"Year {self.current_year}: {deaths} deaths "
                   f"(age: {deaths_by_cause['age']}, "
                   f"density: {deaths_by_cause['density']}, "
                   f"stochastic: {deaths_by_cause['stochastic']})")
    
    def reproduce(self, breeding_habitat_quality: float = 1.0,
                  base_birth_rate: float = 1.7):
        """Generate offspring based on breeding population and habitat quality"""
        breeding_females = [ind for ind in self.individuals 
                          if ind.sex == Sex.FEMALE and ind.is_breeding_age]
        
        if not breeding_females:
            logger.info("No breeding females available")
            return
        
        # Adjust birth rate by habitat quality
        effective_birth_rate = base_birth_rate * breeding_habitat_quality
        
        new_offspring = []
        
        for female in breeding_females:
            # Determine number of fawns (Poisson distribution)
            num_fawns = np.random.poisson(effective_birth_rate)
            num_fawns = min(num_fawns, 3)  # Maximum 3 fawns per doe
            
            if num_fawns > 0:
                # Find potential fathers (simplified - random selection)
                potential_fathers = [ind for ind in self.individuals 
                                   if ind.sex == Sex.MALE and ind.is_breeding_age]
                
                if potential_fathers:
                    father = np.random.choice(potential_fathers)
                    
                    for _ in range(num_fawns):
                        offspring = self._create_individual(
                            age=0, 
                            parent1=female, 
                            parent2=father
                        )
                        new_offspring.append(offspring)
        
        self.individuals.extend(new_offspring)
        logger.info(f"Year {self.current_year}: {len(new_offspring)} fawns born "
                   f"from {len(breeding_females)} breeding females")
    
    def get_population_summary(self) -> Dict:
        """Get current population summary statistics"""
        if not self.individuals:
            return {'total': 0, 'males': 0, 'females': 0}
        
        return {
            'total': len(self.individuals),
            'males': sum(1 for ind in self.individuals if ind.sex == Sex.MALE),
            'females': sum(1 for ind in self.individuals if ind.sex == Sex.FEMALE),
            'breeding_females': sum(1 for ind in self.individuals 
                                  if ind.sex == Sex.FEMALE and ind.is_breeding_age),
            'fawns': sum(1 for ind in self.individuals 
                        if ind.age_class == AgeClass.FAWN),
            'avg_age': np.mean([ind.age for ind in self.individuals]),
            'avg_body_weight': np.mean([ind.body_weight for ind in self.individuals])
        }
    
    def record_metrics(self, habitat_quality: float = 1.0):
        """Record annual population metrics"""
        return self.metrics.record_year(self.current_year, self.individuals, 
                                       habitat_quality)

# Example usage and testing
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Create and run a simple simulation
    population = DeerPopulation(initial_size=50)
    
    print("Initial population summary:")
    print(population.get_population_summary())
    
    # Run 10 years of simulation
    for year in range(10):
        population.age_population()
        population.apply_mortality(carrying_capacity=100)
        population.reproduce(breeding_habitat_quality=1.0)
        metrics = population.record_metrics()
        
        print(f"Year {year + 1}: Population = {metrics['total_population']}, "
              f"Births this year = {metrics['fawns']}")
    
    # Display final results
    print("\nFinal population summary:")
    print(population.get_population_summary())
    
    # Convert to DataFrame for analysis
    df = population.metrics.to_dataframe()
    print("\nPopulation history:")
    print(df[['year', 'total_population', 'males', 'females', 'fawns']].head())
