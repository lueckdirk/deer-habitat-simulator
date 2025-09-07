# src/core/genetics.py
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass, field
from enum import Enum
import json
import logging

logger = logging.getLogger(__name__)

class TraitType(Enum):
    QUANTITATIVE = "quantitative"  # Continuous traits (body weight, antler score)
    QUALITATIVE = "qualitative"    # Discrete traits (coat color)
    THRESHOLD = "threshold"        # Binary traits with genetic threshold

@dataclass
class Gene:
    """Represents a single gene with its alleles"""
    name: str
    trait_type: TraitType
    allele1: float
    allele2: float
    dominance: Optional[float] = None  # For qualitative traits
    
    @property
    def genotype_value(self) -> float:
        """Calculate genotypic value (additive + dominance effects)"""
        if self.trait_type == TraitType.QUANTITATIVE:
            # Additive model: both alleles contribute equally
            return (self.allele1 + self.allele2) / 2
        elif self.trait_type == TraitType.QUALITATIVE and self.dominance is not None:
            # Dominance model
            return max(self.allele1, self.allele2) if self.dominance > 0.5 else min(self.allele1, self.allele2)
        else:
            return (self.allele1 + self.allele2) / 2

@dataclass
class GeneticProfile:
    """Complete genetic profile of an individual"""
    individual_id: str
    genes: Dict[str, Gene] = field(default_factory=dict)
    breeding_value: Dict[str, float] = field(default_factory=dict)
    
    def add_gene(self, trait_name: str, gene: Gene):
        """Add a gene to the profile"""
        self.genes[trait_name] = gene
        self.breeding_value[trait_name] = gene.genotype_value
    
    def get_phenotype(self, trait_name: str, environmental_variance: float = 0.0) -> float:
        """Calculate phenotype from genotype + environment"""
        if trait_name not in self.genes:
            return 0.0
        
        genotypic_value = self.genes[trait_name].genotype_value
        environmental_effect = np.random.normal(0, np.sqrt(environmental_variance))
        
        return genotypic_value + environmental_effect
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert genetic profile to dictionary for storage"""
        return {
            'individual_id': self.individual_id,
            'genes': {
                trait: {
                    'name': gene.name,
                    'trait_type': gene.trait_type.value,
                    'allele1': gene.allele1,
                    'allele2': gene.allele2,
                    'dominance': gene.dominance
                } for trait, gene in self.genes.items()
            },
            'breeding_value': self.breeding_value
        }

class TraitDefinition:
    """Defines the genetic architecture of a trait"""
    def __init__(self, name: str, trait_type: TraitType, 
                 heritability: float = 0.5,
                 genetic_variance: float = 1.0,
                 environmental_variance: float = 1.0,
                 num_loci: int = 1,
                 allele_effects: Optional[List[float]] = None):
        self.name = name
        self.trait_type = trait_type
        self.heritability = heritability
        self.genetic_variance = genetic_variance
        self.environmental_variance = environmental_variance
        self.num_loci = num_loci
        self.allele_effects = allele_effects or self._generate_allele_effects()
        
        # Calculate variance components
        self.phenotypic_variance = genetic_variance + environmental_variance
        self.additive_variance = heritability * self.phenotypic_variance
    
    def _generate_allele_effects(self) -> List[float]:
        """Generate allele effects for multiple loci"""
        return np.random.normal(0, np.sqrt(self.genetic_variance / self.num_loci), 
                               self.num_loci * 2).tolist()

class GeneticSystem:
    """Manages genetic traits and inheritance for deer population"""
    
    def __init__(self, trait_definitions: Optional[Dict[str, TraitDefinition]] = None):
        self.trait_definitions = trait_definitions or self._default_traits()
        self.mutation_rate = 0.001
        self.population_genetics = {}  # Store genetic profiles by individual ID
        
        logger.info(f"Initialized genetic system with {len(self.trait_definitions)} traits")
    
    def _default_traits(self) -> Dict[str, TraitDefinition]:
        """Define default genetic traits for deer"""
        traits = {
            'body_weight': TraitDefinition(
                name='body_weight',
                trait_type=TraitType.QUANTITATIVE,
                heritability=0.6,
                genetic_variance=144,  # SD = 12kg
                environmental_variance=96,
                num_loci=5
            ),
            'antler_score': TraitDefinition(
                name='antler_score',
                trait_type=TraitType.QUANTITATIVE,
                heritability=0.5,
                genetic_variance=312.5,  # SD = ~17.7 points
                environmental_variance=312.5,
                num_loci=3
            ),
            'survival_adaptation': TraitDefinition(
                name='survival_adaptation',
                trait_type=TraitType.QUANTITATIVE,
                heritability=0.3,
                genetic_variance=0.12,
                environmental_variance=0.28,
                num_loci=4
            ),
            'coat_color': TraitDefinition(
                name='coat_color',
                trait_type=TraitType.QUALITATIVE,
                heritability=0.8,
                genetic_variance=1.0,
                environmental_variance=0.25,
                num_loci=1
            )
        }
        return traits
    
    def create_genetic_profile(self, individual_id: str, 
                              parent1_profile: Optional[GeneticProfile] = None,
                              parent2_profile: Optional[GeneticProfile] = None) -> GeneticProfile:
        """Create genetic profile for new individual"""
        profile = GeneticProfile(individual_id)
        
        for trait_name, trait_def in self.trait_definitions.items():
            if parent1_profile and parent2_profile:
                # Inherit from parents
                gene = self._inherit_gene(trait_name, trait_def, 
                                        parent1_profile, parent2_profile)
            else:
                # Create founder individual
                gene = self._create_founder_gene(trait_name, trait_def)
            
            profile.add_gene(trait_name, gene)
        
        self.population_genetics[individual_id] = profile
        return profile
    
    def _create_founder_gene(self, trait_name: str, trait_def: TraitDefinition) -> Gene:
        """Create gene for founder individual from population distribution"""
        if trait_def.trait_type == TraitType.QUANTITATIVE:
            # Sample alleles from normal distribution
            allele1 = np.random.normal(0, np.sqrt(trait_def.genetic_variance / 2))
            allele2 = np.random.normal(0, np.sqrt(trait_def.genetic_variance / 2))
        elif trait_def.trait_type == TraitType.QUALITATIVE:
            # Sample discrete alleles
            allele1 = np.random.choice([0, 1])
            allele2 = np.random.choice([0, 1])
        else:
            allele1 = np.random.normal(0, 1)
            allele2 = np.random.normal(0, 1)
        
        return Gene(
            name=trait_name,
            trait_type=trait_def.trait_type,
            allele1=allele1,
            allele2=allele2,
            dominance=0.7 if trait_def.trait_type == TraitType.QUALITATIVE else None
        )
    
    def _inherit_gene(self, trait_name: str, trait_def: TraitDefinition,
                     parent1_profile: GeneticProfile, 
                     parent2_profile: GeneticProfile) -> Gene:
        """Inherit gene from two parents using Mendelian inheritance"""
        parent1_gene = parent1_profile.genes[trait_name]
        parent2_gene = parent2_profile.genes[trait_name]
        
        # Randomly select one allele from each parent
        p1_allele = parent1_gene.allele1 if np.random.random() < 0.5 else parent1_gene.allele2
        p2_allele = parent2_gene.allele1 if np.random.random() < 0.5 else parent2_gene.allele2
        
        # Apply mutations
        if np.random.random() < self.mutation_rate:
            p1_allele += np.random.normal(0, np.sqrt(trait_def.genetic_variance * 0.01))
        if np.random.random() < self.mutation_rate:
            p2_allele += np.random.normal(0, np.sqrt(trait_def.genetic_variance * 0.01))
        
        return Gene(
            name=trait_name,
            trait_type=trait_def.trait_type,
            allele1=p1_allele,
            allele2=p2_allele,
            dominance=parent1_gene.dominance  # Assume same dominance pattern
        )
    
    def calculate_breeding_value(self, individual_id: str, trait_name: str) -> float:
        """Calculate breeding value (genetic merit) for a trait"""
        if individual_id not in self.population_genetics:
            return 0.0
        
        profile = self.population_genetics[individual_id]
        if trait_name not in profile.genes:
            return 0.0
        
        return profile.genes[trait_name].genotype_value
    
    def calculate_phenotype(self, individual_id: str, trait_name: str,
                          environmental_factors: Dict[str, float] = None) -> float:
        """Calculate phenotype including environmental effects"""
        if individual_id not in self.population_genetics:
            return 0.0
        
        profile = self.population_genetics[individual_id]
        trait_def = self.trait_definitions[trait_name]
        
        # Base genetic value
        genetic_value = profile.breeding_value[trait_name]
        
        # Environmental effects
        env_variance = trait_def.environmental_variance
        if environmental_factors:
            # Modify environmental variance based on factors
            habitat_quality = environmental_factors.get('habitat_quality', 1.0)
            stress_level = environmental_factors.get('stress_level', 0.0)
            
            env_variance *= (2.0 - habitat_quality)  # Poor habitat increases variance
            env_variance *= (1.0 + stress_level)     # Stress increases variance
        
        environmental_effect = np.random.normal(0, np.sqrt(env_variance))
        
        phenotype = genetic_value + environmental_effect
        
        # Apply trait-specific constraints
        if trait_name == 'body_weight':
            phenotype = max(20, phenotype)  # Minimum weight
        elif trait_name == 'antler_score':
            phenotype = max(0, phenotype)   # Non-negative antler score
        elif trait_name == 'survival_adaptation':
            phenotype = max(0.1, min(2.0, phenotype))  # Bounded survival
        
        return phenotype
    
    def get_population_genetic_summary(self) -> Dict[str, Any]:
        """Calculate genetic diversity metrics for the population"""
        if not self.population_genetics:
            return {}
        
        summary = {}
        
        for trait_name in self.trait_definitions:
            trait_values = []
            allele_frequencies = {'allele1': [], 'allele2': []}
            
            for profile in self.population_genetics.values():
                if trait_name in profile.genes:
                    gene = profile.genes[trait_name]
                    trait_values.append(gene.genotype_value)
                    allele_frequencies['allele1'].append(gene.allele1)
                    allele_frequencies['allele2'].append(gene.allele2)
            
            if trait_values:
                # Genetic diversity metrics
                genetic_variance = np.var(trait_values)
                genetic_mean = np.mean(trait_values)
                
                # Allele frequency diversity (heterozygosity)
                all_alleles = allele_frequencies['allele1'] + allele_frequencies['allele2']
                allele_variance = np.var(all_alleles) if all_alleles else 0
                
                summary[trait_name] = {
                    'genetic_mean': genetic_mean,
                    'genetic_variance': genetic_variance,
                    'genetic_std': np.sqrt(genetic_variance),
                    'allele_diversity': allele_variance,
                    'sample_size': len(trait_values)
                }
        
        # Overall genetic diversity (average across traits)
        if summary:
            avg_variance = np.mean([s['genetic_variance'] for s in summary.values()])
            summary['overall_diversity'] = avg_variance
        
        return summary
    
    def simulate_selection_response(self, trait_name: str, 
                                   selection_intensity: float,
                                   generations: int = 5) -> List[float]:
        """Predict response to selection over multiple generations"""
        trait_def = self.trait_definitions[trait_name]
        h2 = trait_def.heritability
        genetic_std = np.sqrt(trait_def.genetic_variance)
        
        response_per_generation = h2 * selection_intensity * genetic_std
        cumulative_response = []
        
        for gen in range(1, generations + 1):
            # Account for reduced variance over time
            variance_reduction = 1 - (0.1 * gen)  # Simplified model
            cumulative = gen * response_per_generation * variance_reduction
            cumulative_response.append(cumulative)
        
        return cumulative_response
    
    def export_genetics_data(self, filename: str):
        """Export genetic data to JSON file"""
        export_data = {
            'trait_definitions': {
                name: {
                    'name': trait.name,
                    'trait_type': trait.trait_type.value,
                    'heritability': trait.heritability,
                    'genetic_variance': trait.genetic_variance,
                    'environmental_variance': trait.environmental_variance,
                    'num_loci': trait.num_loci
                } for name, trait in self.trait_definitions.items()
            },
            'population_genetics': {
                ind_id: profile.to_dict() 
                for ind_id, profile in self.population_genetics.items()
            }
        }
        
        with open(filename, 'w') as f:
            json.dump(export_data, f, indent=2)
        
        logger.info(f"Exported genetic data to {filename}")

# Example usage and testing
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Create genetic system
    genetics = GeneticSystem()
    
    # Create some founder individuals
    founder1 = genetics.create_genetic_profile("deer_001")
    founder2 = genetics.create_genetic_profile("deer_002")
    
    print("Founder 1 breeding values:")
    for trait in ['body_weight', 'antler_score', 'survival_adaptation']:
        bv = genetics.calculate_breeding_value("deer_001", trait)
        phenotype = genetics.calculate_phenotype("deer_001", trait)
        print(f"  {trait}: BV = {bv:.2f}, Phenotype = {phenotype:.2f}")
    
    print("\nFounder 2 breeding values:")
    for trait in ['body_weight', 'antler_score', 'survival_adaptation']:
        bv = genetics.calculate_breeding_value("deer_002", trait)
        phenotype = genetics.calculate_phenotype("deer_002", trait)
        print(f"  {trait}: BV = {bv:.2f}, Phenotype = {phenotype:.2f}")
    
    # Create offspring
    offspring = genetics.create_genetic_profile("deer_003", founder1, founder2)
    
    print("\nOffspring breeding values:")
    for trait in ['body_weight', 'antler_score', 'survival_adaptation']:
        bv = genetics.calculate_breeding_value("deer_003", trait)
        phenotype = genetics.calculate_phenotype("deer_003", trait, 
                                                {'habitat_quality': 0.8})
        print(f"  {trait}: BV = {bv:.2f}, Phenotype = {phenotype:.2f}")
    
    # Population genetic summary
    print("\nPopulation genetic summary:")
    summary = genetics.get_population_genetic_summary()
    for trait, stats in summary.items():
        if isinstance(stats, dict):
            print(f"  {trait}: Mean = {stats['genetic_mean']:.2f}, "
                  f"Std = {stats['genetic_std']:.2f}")
    
    # Selection response prediction
    print("\nPredicted selection response for body weight:")
    response = genetics.simulate_selection_response('body_weight', 
                                                   selection_intensity=1.5, 
                                                   generations=5)
    for gen, resp in enumerate(response, 1):
        print(f"  Generation {gen}: +{resp:.2f} kg")
    
    # Export data
    genetics.export_genetics_data("test_genetics.json")
    print("\nGenetic data exported successfully!")
