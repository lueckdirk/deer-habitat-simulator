# src/core/habitat.py
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
from dataclasses import dataclass, field
from enum import Enum
import logging
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)

class HabitatType(Enum):
    FOREST_DECIDUOUS = "forest_deciduous"
    FOREST_MIXED = "forest_mixed"
    FOREST_CONIFEROUS = "forest_coniferous"
    AGRICULTURE_CROPLAND = "agriculture_cropland"
    AGRICULTURE_PASTURE = "agriculture_pasture"
    AGRICULTURE_HAY = "agriculture_hay"
    WETLAND_MARSH = "wetland_marsh"
    WETLAND_SWAMP = "wetland_swamp"
    WETLAND_POND = "wetland_pond"
    GRASSLAND_PRAIRIE = "grassland_prairie"
    URBAN_SUBURBAN = "urban_suburban"
    BARREN = "barren"
    WATER = "water"

@dataclass
class HabitatPatch:
    """Represents a single habitat patch with spatial and quality attributes"""
    id: str
    habitat_type: HabitatType
    area_hectares: float
    center_x: float
    center_y: float
    perimeter: float
    edge_to_interior_ratio: float = 0.0
    base_carrying_capacity: float = 0.0
    forage_quality: float = 1.0
    cover_quality: float = 1.0
    water_access: float = 1.0
    disturbance_level: float = 0.0
    connectivity_score: float = 0.0
    
    def __post_init__(self):
        """Calculate derived metrics after initialization"""
        self.edge_to_interior_ratio = self.perimeter / max(self.area_hectares, 0.1)
        self.base_carrying_capacity = self._calculate_base_capacity()
    
    def _calculate_base_capacity(self) -> float:
        """Calculate base carrying capacity based on habitat type and area"""
        # Carrying capacity per hectare by habitat type (deer per hectare)
        capacity_rates = {
            HabitatType.FOREST_DECIDUOUS: 0.8,
            HabitatType.FOREST_MIXED: 0.6,
            HabitatType.FOREST_CONIFEROUS: 0.4,
            HabitatType.AGRICULTURE_CROPLAND: 2.5,
            HabitatType.AGRICULTURE_PASTURE: 1.8,
            HabitatType.AGRICULTURE_HAY: 1.2,
            HabitatType.WETLAND_MARSH: 0.3,
            HabitatType.WETLAND_SWAMP: 0.5,
            HabitatType.WETLAND_POND: 0.1,
            HabitatType.GRASSLAND_PRAIRIE: 1.0,
            HabitatType.URBAN_SUBURBAN: 0.2,
            HabitatType.BARREN: 0.0,
            HabitatType.WATER: 0.0
        }
        
        base_rate = capacity_rates.get(self.habitat_type, 0.5)
        
        # Adjust for edge effects (smaller patches have proportionally more edge)
        if self.area_hectares < 10:
            edge_penalty = 0.7  # High edge effect
        elif self.area_hectares < 50:
            edge_penalty = 0.85  # Moderate edge effect
        else:
            edge_penalty = 1.0   # Minimal edge effect
        
        return self.area_hectares * base_rate * edge_penalty
    
    def get_effective_capacity(self, season: str = "annual", 
                             management_factor: float = 1.0) -> float:
        """Calculate effective carrying capacity with modifiers"""
        base_capacity = self.base_carrying_capacity
        
        # Seasonal adjustments
        seasonal_multipliers = {
            "spring": 1.2,    # New growth, high quality
            "summer": 1.0,    # Peak growing season
            "fall": 0.9,      # Pre-winter preparation
            "winter": 0.6,    # Limited forage availability
            "annual": 0.85    # Average across seasons
        }
        
        seasonal_factor = seasonal_multipliers.get(season, 1.0)
        
        # Quality modifiers
        quality_factor = (self.forage_quality * 0.4 + 
                         self.cover_quality * 0.3 + 
                         self.water_access * 0.2 + 
                         (1 - self.disturbance_level) * 0.1)
        
        # Connectivity bonus (connected habitats support more deer)
        connectivity_bonus = 1.0 + (self.connectivity_score * 0.2)
        
        effective_capacity = (base_capacity * seasonal_factor * 
                             quality_factor * connectivity_bonus * 
                             management_factor)
        
        return max(0, effective_capacity)
    
    def to_dict(self) -> Dict:
        """Convert habitat patch to dictionary for export"""
        return {
            'id': self.id,
            'habitat_type': self.habitat_type.value,
            'area_hectares': self.area_hectares,
            'center_x': self.center_x,
            'center_y': self.center_y,
            'base_carrying_capacity': self.base_carrying_capacity,
            'forage_quality': self.forage_quality,
            'cover_quality': self.cover_quality,
            'water_access': self.water_access,
            'connectivity_score': self.connectivity_score
        }

class HabitatQualityCalculator(ABC):
    """Abstract base class for habitat quality calculations"""
    
    @abstractmethod
    def calculate_forage_quality(self, patch: HabitatPatch, 
                               environmental_factors: Dict) -> float:
        pass
    
    @abstractmethod
    def calculate_cover_quality(self, patch: HabitatPatch,
                              environmental_factors: Dict) -> float:
        pass

class StandardQualityCalculator(HabitatQualityCalculator):
    """Standard habitat quality calculator based on ecological principles"""
    
    def calculate_forage_quality(self, patch: HabitatPatch, 
                               environmental_factors: Dict) -> float:
        """Calculate forage quality based on habitat type and conditions"""
        base_quality = {
            HabitatType.FOREST_DECIDUOUS: 0.7,
            HabitatType.FOREST_MIXED: 0.6,
            HabitatType.FOREST_CONIFEROUS: 0.4,
            HabitatType.AGRICULTURE_CROPLAND: 0.9,
            HabitatType.AGRICULTURE_PASTURE: 0.8,
            HabitatType.AGRICULTURE_HAY: 0.7,
            HabitatType.WETLAND_MARSH: 0.5,
            HabitatType.WETLAND_SWAMP: 0.6,
            HabitatType.GRASSLAND_PRAIRIE: 0.8,
            HabitatType.URBAN_SUBURBAN: 0.3
        }.get(patch.habitat_type, 0.5)
        
        # Environmental modifiers
        precipitation = environmental_factors.get('precipitation', 1.0)
        temperature = environmental_factors.get('temperature', 1.0)
        soil_fertility = environmental_factors.get('soil_fertility', 1.0)
        
        # Precipitation effect (optimal around 1.0, declining at extremes)
        precip_effect = 1.0 - abs(precipitation - 1.0) * 0.3
        
        # Temperature effect (similar optimal curve)
        temp_effect = 1.0 - abs(temperature - 1.0) * 0.2
        
        quality = base_quality * precip_effect * temp_effect * soil_fertility
        return max(0.1, min(1.0, quality))
    
    def calculate_cover_quality(self, patch: HabitatPatch,
                              environmental_factors: Dict) -> float:
        """Calculate cover quality for predator avoidance and weather protection"""
        base_cover = {
            HabitatType.FOREST_DECIDUOUS: 0.9,
            HabitatType.FOREST_MIXED: 0.8,
            HabitatType.FOREST_CONIFEROUS: 0.7,
            HabitatType.AGRICULTURE_CROPLAND: 0.3,
            HabitatType.AGRICULTURE_PASTURE: 0.2,
            HabitatType.WETLAND_MARSH: 0.6,
            HabitatType.WETLAND_SWAMP: 0.8,
            HabitatType.GRASSLAND_PRAIRIE: 0.4,
            HabitatType.URBAN_SUBURBAN: 0.5
        }.get(patch.habitat_type, 0.5)
        
        # Adjust for patch size (larger patches provide better cover)
        size_factor = min(1.0, np.log(patch.area_hectares + 1) / np.log(100))
        
        # Disturbance reduces cover quality
        disturbance_factor = 1.0 - patch.disturbance_level
        
        return base_cover * size_factor * disturbance_factor

@dataclass
class ManagementAction:
    """Represents a habitat management intervention"""
    name: str
    target_patches: List[str]
    start_year: int
    duration_years: int
    effects: Dict[str, float]  # Effect on habitat attributes
    cost_per_hectare: float = 0.0
    
    def apply_effects(self, patch: HabitatPatch, current_year: int) -> bool:
        """Apply management effects to a patch if active"""
        if (current_year >= self.start_year and 
            current_year < self.start_year + self.duration_years and
            patch.id in self.target_patches):
            
            for attribute, effect in self.effects.items():
                if hasattr(patch, attribute):
                    current_value = getattr(patch, attribute)
                    new_value = max(0, min(1, current_value + effect))
                    setattr(patch, attribute, new_value)
            
            return True
        return False

class HabitatManager:
    """Main habitat management system"""
    
    def __init__(self, quality_calculator: HabitatQualityCalculator = None):
        self.patches: Dict[str, HabitatPatch] = {}
        self.connectivity_matrix: Optional[np.ndarray] = None
        self.quality_calculator = quality_calculator or StandardQualityCalculator()
        self.management_actions: List[ManagementAction] = []
        self.environmental_history: List[Dict] = []
        
        logger.info("Initialized habitat manager")
    
    def add_patch(self, patch: HabitatPatch):
        """Add a habitat patch to the system"""
        self.patches[patch.id] = patch
        logger.debug(f"Added habitat patch {patch.id} "
                    f"({patch.habitat_type.value}, {patch.area_hectares:.1f} ha)")
    
    def remove_patch(self, patch_id: str):
        """Remove a habitat patch"""
        if patch_id in self.patches:
            del self.patches[patch_id]
            logger.debug(f"Removed habitat patch {patch_id}")
    
    def calculate_connectivity_matrix(self, max_distance: float = 5000.0):
        """Calculate connectivity between habitat patches"""
        patch_list = list(self.patches.values())
        n_patches = len(patch_list)
        
        if n_patches == 0:
            self.connectivity_matrix = np.array([])
            return
        
        # Initialize connectivity matrix
        self.connectivity_matrix = np.zeros((n_patches, n_patches))
        
        for i, patch_i in enumerate(patch_list):
            for j, patch_j in enumerate(patch_list):
                if i != j:
                    # Calculate Euclidean distance
                    distance = np.sqrt((patch_i.center_x - patch_j.center_x)**2 + 
                                     (patch_i.center_y - patch_j.center_y)**2)
                    
                    if distance <= max_distance:
                        # Connectivity decreases exponentially with distance
                        connectivity = np.exp(-distance / (max_distance / 3))
                        
                        # Weight by patch quality
                        source_quality = (patch_i.forage_quality + patch_i.cover_quality) / 2
                        target_quality = (patch_j.forage_quality + patch_j.cover_quality) / 2
                        quality_weight = (source_quality + target_quality) / 2
                        
                        self.connectivity_matrix[i, j] = connectivity * quality_weight
        
        # Update connectivity scores for patches
        for i, patch in enumerate(patch_list):
            patch.connectivity_score = np.sum(self.connectivity_matrix[i, :])
        
        logger.info(f"Calculated connectivity matrix for {n_patches} patches")
    
    def update_habitat_quality(self, environmental_factors: Dict, year: int):
        """Update habitat quality based on environmental conditions"""
        for patch in self.patches.values():
            patch.forage_quality = self.quality_calculator.calculate_forage_quality(
                patch, environmental_factors)
            patch.cover_quality = self.quality_calculator.calculate_cover_quality(
                patch, environmental_factors)
        
        # Record environmental conditions
        env_record = environmental_factors.copy()
        env_record['year'] = year
        self.environmental_history.append(env_record)
        
        logger.debug(f"Updated habitat quality for year {year}")
    
    def apply_management_actions(self, current_year: int):
        """Apply active management actions"""
        actions_applied = 0
        
        for action in self.management_actions:
            for patch in self.patches.values():
                if action.apply_effects(patch, current_year):
                    actions_applied += 1
        
        if actions_applied > 0:
            logger.info(f"Applied {actions_applied} management actions in year {current_year}")
    
    def get_total_carrying_capacity(self, season: str = "annual",
                                  management_factor: float = 1.0) -> float:
        """Calculate total carrying capacity across all patches"""
        total_capacity = sum(patch.get_effective_capacity(season, management_factor)
                           for patch in self.patches.values())
        return total_capacity
    
    def get_habitat_summary(self) -> Dict:
        """Get summary statistics for all habitat patches"""
        if not self.patches:
            return {}
        
        patches = list(self.patches.values())
        
        # Area by habitat type
        area_by_type = {}
        for patch in patches:
            habitat_type = patch.habitat_type.value
            area_by_type[habitat_type] = area_by_type.get(habitat_type, 0) + patch.area_hectares
        
        # Quality metrics
        forage_qualities = [p.forage_quality for p in patches]
        cover_qualities = [p.cover_quality for p in patches]
        
        summary = {
            'total_patches': len(patches),
            'total_area_hectares': sum(p.area_hectares for p in patches),
            'area_by_habitat_type': area_by_type,
            'total_carrying_capacity': self.get_total_carrying_capacity(),
            'average_forage_quality': np.mean(forage_qualities),
            'average_cover_quality': np.mean(cover_qualities),
            'average_connectivity': np.mean([p.connectivity_score for p in patches]),
            'patch_size_distribution': {
                'min': min(p.area_hectares for p in patches),
                'max': max(p.area_hectares for p in patches),
                'mean': np.mean([p.area_hectares for p in patches]),
                'std': np.std([p.area_hectares for p in patches])
            }
        }
        
        return summary
    
    def simulate_habitat_succession(self, years: int, succession_rates: Dict = None):
        """Simulate natural habitat succession over time"""
        if not succession_rates:
            succession_rates = self._default_succession_rates()
        
        for year in range(years):
            for patch in self.patches.values():
                current_type = patch.habitat_type
                
                if current_type in succession_rates:
                    transitions = succession_rates[current_type]
                    
                    # Stochastic transition
                    random_val = np.random.random()
                    cumulative_prob = 0
                    
                    for target_type, probability in transitions.items():
                        cumulative_prob += probability
                        if random_val <= cumulative_prob:
                            patch.habitat_type = HabitatType(target_type)
                            # Recalculate carrying capacity after transition
                            patch.base_carrying_capacity = patch._calculate_base_capacity()
                            logger.debug(f"Patch {patch.id} transitioned from "
                                       f"{current_type.value} to {target_type}")
                            break
    
    def _default_succession_rates(self) -> Dict:
        """Default habitat succession transition probabilities per year"""
        return {
            HabitatType.GRASSLAND_PRAIRIE: {
                'grassland_prairie': 0.95,
                'forest_deciduous': 0.04,
                'forest_mixed': 0.01
            },
            HabitatType.AGRICULTURE_CROPLAND: {
                'agriculture_cropland': 0.98,
                'grassland_prairie': 0.015,
                'forest_deciduous': 0.005
            },
            HabitatType.FOREST_DECIDUOUS: {
                'forest_deciduous': 0.99,
                'forest_mixed': 0.01
            }
        }
    
    def export_habitat_data(self) -> pd.DataFrame:
        """Export habitat data as pandas DataFrame"""
        if not self.patches:
            return pd.DataFrame()
        
        data = [patch.to_dict() for patch in self.patches.values()]
        return pd.DataFrame(data)
    
    def add_management_action(self, action: ManagementAction):
        """Add a management action to the system"""
        self.management_actions.append(action)
        logger.info(f"Added management action '{action.name}' "
                   f"targeting {len(action.target_patches)} patches")

# Example usage and testing
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Create habitat manager
    habitat_manager = HabitatManager()
    
    # Add some example habitat patches
    patches = [
        HabitatPatch("patch_001", HabitatType.FOREST_DECIDUOUS, 25.0, 100, 200, 2000),
        HabitatPatch("patch_002", HabitatType.AGRICULTURE_CROPLAND, 15.0, 150, 180, 1600),
        HabitatPatch("patch_003", HabitatType.WETLAND_MARSH, 8.0, 120, 250, 1200),
        HabitatPatch("patch_004", HabitatType.GRASSLAND_PRAIRIE, 30.0, 200, 220, 2200)
    ]
    
    for patch in patches:
        habitat_manager.add_patch(patch)
    
    # Calculate connectivity
    habitat_manager.calculate_connectivity_matrix()
    
    # Update habitat quality with environmental factors
    environmental_factors = {
        'precipitation': 1.1,
        'temperature': 0.9,
        'soil_fertility': 1.2
    }
    habitat_manager.update_habitat_quality(environmental_factors, year=1)
    
    # Add management action
    food_plot_action = ManagementAction(
        name="Food Plot Enhancement",
        target_patches=["patch_002"],
        start_year=2,
        duration_years=5,
        effects={'forage_quality': 0.2, 'disturbance_level': 0.1},
        cost_per_hectare=500.0
    )
    habitat_manager.add_management_action(food_plot_action)
    
    # Get habitat summary
    print("Habitat Summary:")
    summary = habitat_manager.get_habitat_summary()
    print(f"Total area: {summary['total_area_hectares']:.1f} hectares")
    print(f"Total carrying capacity: {summary['total_carrying_capacity']:.1f} deer")
    print(f"Average forage quality: {summary['average_forage_quality']:.2f}")
    
    print("\nArea by habitat type:")
    for habitat_type, area in summary['area_by_habitat_type'].items():
        print(f"  {habitat_type}: {area:.1f} ha")
    
    # Test seasonal capacity variation
    print("\nSeasonal carrying capacity:")
    for season in ['spring', 'summer', 'fall', 'winter']:
        capacity = habitat_manager.get_total_carrying_capacity(season)
        print(f"  {season.capitalize()}: {capacity:.1f} deer")
    
    # Export habitat data
    habitat_df = habitat_manager.export_habitat_data()
    print(f"\nExported habitat data with {len(habitat_df)} patches")
    print(habitat_df[['id', 'habitat_type', 'area_hectares', 'base_carrying_capacity']].head())
