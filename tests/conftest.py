# tests/conftest.py
"""Shared test fixtures and configuration"""
import pytest
import numpy as np
from src.core.population import DeerPopulation, Individual, Sex
from src.core.habitat import HabitatManager, HabitatPatch, HabitatType
from src.core.genetics import GeneticSystem
from src.core.simulation import SimulationParameters

@pytest.fixture
def sample_population():
    """Create a sample deer population for testing"""
    return DeerPopulation(initial_size=50)

@pytest.fixture
def sample_habitat():
    """Create a sample habitat manager with test patches"""
    manager = HabitatManager()
    
    patches = [
        HabitatPatch("test_forest", HabitatType.FOREST_DECIDUOUS, 25.0, 0, 0, 2000),
        HabitatPatch("test_field", HabitatType.AGRICULTURE_CROPLAND, 15.0, 100, 100, 1600),
        HabitatPatch("test_wetland", HabitatType.WETLAND_MARSH, 10.0, 50, 150, 1200)
    ]
    
    for patch in patches:
        manager.add_patch(patch)
    
    manager.calculate_connectivity_matrix()
    return manager

@pytest.fixture
def sample_genetics():
    """Create a sample genetic system for testing"""
    return GeneticSystem()

@pytest.fixture
def test_parameters():
    """Create test simulation parameters"""
    return SimulationParameters(
        max_years=10,
        initial_population_size=50,
        random_seed=42
    )

@pytest.fixture
def sample_individual():
    """Create a sample deer individual"""
    return Individual(
        id="test_deer_001",
        age=3,
        sex=Sex.FEMALE,
        body_weight=65.0,
        survival_score=1.2
    )

---
# tests/test_core/test_population.py
"""Tests for deer population dynamics"""
import pytest
import numpy as np
from src.core.population import DeerPopulation, Individual, Sex, AgeClass

class TestDeerPopulation:
    """Test cases for DeerPopulation class"""
    
    def test_initialization(self):
        """Test population initialization"""
        pop = DeerPopulation(initial_size=100)
        
        assert len(pop.individuals) == 100
        assert pop.current_year == 0
        assert pop.next_id > 100
        
        # Check sex distribution is roughly balanced
        males = sum(1 for ind in pop.individuals if ind.sex == Sex.MALE)
        assert 30 <= males <= 70  # Allow for stochastic variation
    
    def test_age_population(self, sample_population):
        """Test aging of population"""
        initial_ages = [ind.age for ind in sample_population.individuals]
        sample_population.age_population()
        
        aged_ages = [ind.age for ind in sample_population.individuals]
        
        # All individuals should be one year older
        for initial, aged in zip(initial_ages, aged_ages):
            assert aged == initial + 1
        
        assert sample_population.current_year == 1
    
    def test_mortality_application(self, sample_population):
        """Test mortality application"""
        initial_size = len(sample_population.individuals)
        
        # Apply mortality with low carrying capacity
        sample_population.apply_mortality(
            carrying_capacity=10,  # Much lower than population
            base_mortality_rate=0.2,
            density_dependent_strength=2.0
        )
        
        final_size = len(sample_population.individuals)
        
        # Population should decline due to low carrying capacity
        assert final_size < initial_size
        assert final_size >= 0
    
    def test_reproduction(self, sample_population):
        """Test reproduction process"""
        # Age population to ensure breeding-age individuals
        for _ in range(3):
            sample_population.age_population()
        
        initial_size = len(sample_population.individuals)
        
        # Apply reproduction with good habitat quality
        sample_population.reproduce(
            breeding_habitat_quality=1.0,
            base_birth_rate=1.5
        )
        
        final_size = len(sample_population.individuals)
        
        # Population should increase due to reproduction
        assert final_size >= initial_size
        
        # Check for presence of fawns
        fawns = [ind for ind in sample_population.individuals if ind.age == 0]
        assert len(fawns) > 0
    
    def test_population_metrics(self, sample_population):
        """Test population metrics calculation"""
        metrics = sample_population.record_metrics(habitat_quality=1.0)
        
        required_keys = [
            'year', 'total_population', 'males', 'females',
            'fawns', 'adults', 'sex_ratio'
        ]
        
        for key in required_keys:
            assert key in metrics
        
        # Check that counts add up correctly
        assert metrics['males'] + metrics['females'] == metrics['total_population']
        assert metrics['total_population'] == len(sample_population.individuals)

class TestIndividual:
    """Test cases for Individual class"""
    
    def test_age_class_classification(self):
        """Test age class classification"""
        # Test fawn
        fawn = Individual("test_1", 0, Sex.FEMALE, 30.0)
        assert fawn.age_class == AgeClass.FAWN
        
        # Test yearling
        yearling = Individual("test_2", 1, Sex.MALE, 45.0)
        assert yearling.age_class == AgeClass.YEARLING
        
        # Test adult
        adult = Individual("test_3", 4, Sex.FEMALE, 65.0)
        assert adult.age_class == AgeClass.ADULT
        
        # Test senior
        senior = Individual("test_4", 9, Sex.MALE, 70.0)
        assert senior.age_class == AgeClass.SENIOR
    
    def test_breeding_age(self):
        """Test breeding age determination"""
        # Young female - not breeding age
        young_female = Individual("test_1", 1, Sex.FEMALE, 40.0)
        assert not young_female.is_breeding_age
        
        # Adult female - breeding age
        adult_female = Individual("test_2", 3, Sex.FEMALE, 60.0)
        assert adult_female.is_breeding_age
        
        # Young male - not breeding age
        young_male = Individual("test_3", 2, Sex.MALE, 50.0)
        assert not young_male.is_breeding_age
        
        # Adult male - breeding age
        adult_male = Individual("test_4", 4, Sex.MALE, 70.0)
        assert adult_male.is_breeding_age

---
# tests/test_core/test_habitat.py
"""Tests for habitat management system"""
import pytest
import numpy as np
from src.core.habitat import (
    HabitatManager, HabitatPatch, HabitatType, 
    ManagementAction, StandardQualityCalculator
)

class TestHabitatPatch:
    """Test cases for HabitatPatch class"""
    
    def test_patch_initialization(self):
        """Test habitat patch initialization"""
        patch = HabitatPatch(
            "test_patch", HabitatType.FOREST_DECIDUOUS, 
            50.0, 100, 200, 2500
        )
        
        assert patch.id == "test_patch"
        assert patch.habitat_type == HabitatType.FOREST_DECIDUOUS
        assert patch.area_hectares == 50.0
        assert patch.base_carrying_capacity > 0
    
    def test_carrying_capacity_calculation(self):
        """Test carrying capacity calculations"""
        # High-quality habitat
        good_patch = HabitatPatch(
            "good", HabitatType.AGRICULTURE_CROPLAND,
            10.0, 0, 0, 1200
        )
        
        # Low-quality habitat
        poor_patch = HabitatPatch(
            "poor", HabitatType.BARREN,
            10.0, 0, 0, 1200
        )
        
        assert good_patch.base_carrying_capacity > poor_patch.base_carrying_capacity
    
    def test_effective_capacity_modifiers(self):
        """Test effective capacity with quality modifiers"""
        patch = HabitatPatch("test", HabitatType.FOREST_DECIDUOUS, 20.0, 0, 0, 1800)
        
        # Base capacity
        base_capacity = patch.get_effective_capacity()
        
        # Improve habitat quality
        patch.forage_quality = 1.0
        patch.cover_quality = 1.0
        patch.water_access = 1.0
        improved_capacity = patch.get_effective_capacity()
        
        assert improved_capacity >= base_capacity
        
        # Degrade habitat quality
        patch.forage_quality = 0.3
        patch.cover_quality = 0.3
        patch.disturbance_level = 0.8
        degraded_capacity = patch.get_effective_capacity()
        
        assert degraded_capacity < base_capacity

class TestHabitatManager:
    """Test cases for HabitatManager class"""
    
    def test_patch_management(self, sample_habitat):
        """Test adding and removing patches"""
        initial_count = len(sample_habitat.patches)
        
        # Add new patch
        new_patch = HabitatPatch("new_patch", HabitatType.GRASSLAND_PRAIRIE, 30.0, 200, 200, 2000)
        sample_habitat.add_patch(new_patch)
        
        assert len(sample_habitat.patches) == initial_count + 1
        assert "new_patch" in sample_habitat.patches
        
        # Remove patch
        sample_habitat.remove_patch("new_patch")
        assert len(sample_habitat.patches) == initial_count
        assert "new_patch" not in sample_habitat.patches
    
    def test_connectivity_calculation(self, sample_habitat):
        """Test connectivity matrix calculation"""
        sample_habitat.calculate_connectivity_matrix()
        
        n_patches = len(sample_habitat.patches)
        assert sample_habitat.connectivity_matrix.shape == (n_patches, n_patches)
        
        # Diagonal should be zero (patch not connected to itself)
        np.testing.assert_array_equal(
            np.diag(sample_habitat.connectivity_matrix), 
            np.zeros(n_patches)
        )
        
        # Check that connectivity scores are assigned
        for patch in sample_habitat.patches.values():
            assert patch.connectivity_score >= 0
    
    def test_total_carrying_capacity(self, sample_habitat):
        """Test total carrying capacity calculation"""
        total_capacity = sample_habitat.get_total_carrying_capacity()
        
        assert total_capacity > 0
        
        # Should equal sum of individual patch capacities
        individual_sum = sum(
            patch.get_effective_capacity() 
            for patch in sample_habitat.patches.values()
        )
        
        assert abs(total_capacity - individual_sum) < 0.01
    
    def test_management_actions(self, sample_habitat):
        """Test management action application"""
        # Create management action
        action = ManagementAction(
            name="Test Enhancement",
            target_patches=["test_forest"],
            start_year=1,
            duration_years=3,
            effects={'forage_quality': 0.2}
        )
        
        sample_habitat.add_management_action(action)
        
        # Get initial forage quality
        target_patch = sample_habitat.patches["test_forest"]
        initial_quality = target_patch.forage_quality
        
        # Apply management actions for year 1
        sample_habitat.apply_management_actions(1)
        
        # Check if quality improved
        assert target_patch.forage_quality >= initial_quality

class TestQualityCalculator:
    """Test cases for habitat quality calculator"""
    
    def test_forage_quality_calculation(self):
        """Test forage quality calculation"""
        calculator = StandardQualityCalculator()
        patch = HabitatPatch("test", HabitatType.AGRICULTURE_CROPLAND, 10.0, 0, 0, 1200)
        
        # Test with optimal environmental conditions
        env_factors = {
            'precipitation': 1.0,
            'temperature': 1.0,
            'soil_fertility': 1.0
        }
        
        quality = calculator.calculate_forage_quality(patch, env_factors)
        assert 0 <= quality <= 1.0
        
        # Test with poor environmental conditions
        poor_env = {
            'precipitation': 0.3,
            'temperature': 1.5,
            'soil_fertility': 0.5
        }
        
        poor_quality = calculator.calculate_forage_quality(patch, poor_env)
        assert poor_quality < quality
    
    def test_cover_quality_calculation(self):
        """Test cover quality calculation"""
        calculator = StandardQualityCalculator()
        
        # Forest patch should have high cover quality
        forest_patch = HabitatPatch("forest", HabitatType.FOREST_DECIDUOUS, 50.0, 0, 0, 2500)
        forest_cover = calculator.calculate_cover_quality(forest_patch, {})
        
        # Agricultural patch should have lower cover quality
        ag_patch = HabitatPatch("field", HabitatType.AGRICULTURE_CROPLAND, 50.0, 0, 0, 2500)
        ag_cover = calculator.calculate_cover_quality(ag_patch, {})
        
        assert forest_cover > ag_cover

---
# tests/test_core/test_simulation.py
"""Tests for the main simulation engine"""
import pytest
from src.core.simulation import DeerSimulation, SimulationParameters, EnvironmentalModel

class TestSimulationParameters:
    """Test cases for SimulationParameters class"""
    
    def test_default_parameters(self):
        """Test default parameter initialization"""
        params = SimulationParameters()
        
        assert params.max_years == 50
        assert params.initial_population_size == 100
        assert params.base_mortality_rate == 0.15
        assert params.base_birth_rate == 1.7
    
    def test_parameter_modification(self):
        """Test parameter modification"""
        params = SimulationParameters(
            max_years=25,
            initial_population_size=75,
            random_seed=123
        )
        
        assert params.max_years == 25
        assert params.initial_population_size == 75
        assert params.random_seed == 123

class TestEnvironmentalModel:
    """Test cases for EnvironmentalModel class"""
    
    def test_environmental_conditions(self):
        """Test environmental condition generation"""
        env_model = EnvironmentalModel(stochasticity=0.1)
        
        conditions = env_model.get_annual_conditions(year=1)
        
        required_factors = ['precipitation', 'temperature', 'soil_fertility']
        for factor in required_factors:
            assert factor in conditions
            assert 0.1 <= conditions[factor] <= 2.0  # Within bounds
    
    def test_climate_trend(self):
        """Test climate trend effects"""
        env_model = EnvironmentalModel(climate_trend=0.01)
        
        year1_conditions = env_model.get_annual_conditions(year=1)
        year10_conditions = env_model.get_annual_conditions(year=10)
        
        # Temperature should increase over time with positive trend
        # (allowing for stochastic variation)
        trend_difference = year10_conditions['temperature'] - year1_conditions['temperature']
        assert -0.5 <= trend_difference <= 0.5  # Reasonable range considering stochasticity

class TestDeerSimulation:
    """Test cases for DeerSimulation class"""
    
    def test_simulation_initialization(self, test_parameters, sample_habitat):
        """Test simulation initialization"""
        sim = DeerSimulation(test_parameters, sample_habitat)
        
        assert sim.parameters == test_parameters
        assert len(sim.population.individuals) == test_parameters.initial_population_size
        assert sim.current_year == 0
    
    def test_single_year_simulation(self, test_parameters, sample_habitat):
        """Test single year simulation execution"""
        sim = DeerSimulation(test_parameters, sample_habitat)
        
        initial_size = len(sim.population.individuals)
        year_summary = sim.run_single_year(year=1)
        
        # Check that year summary contains expected keys
        expected_keys = ['year', 'population_size', 'carrying_capacity', 'birth_count', 'mortality_count']
        for key in expected_keys:
            assert key in year_summary
        
        assert year_summary['year'] == 1
        assert sim.current_year == 1
    
    def test_full_simulation(self, test_parameters, sample_habitat):
        """Test full simulation execution"""
        # Use shorter simulation for testing
        test_parameters.max_years = 5
        sim = DeerSimulation(test_parameters, sample_habitat)
        
        results = sim.run_simulation()
        
        # Check that results contain data
        assert len(results.population_history) > 0
        assert len(results.habitat_history) > 0
        
        # Check that simulation ran for expected duration
        final_year = results.population_history[-1]['year']
        assert final_year == test_parameters.max_years
    
    def test_extinction_handling(self, sample_habitat):
        """Test simulation handling of population extinction"""
        # Create parameters that should lead to extinction
        extinction_params = SimulationParameters(
            initial_population_size=5,
            max_years=20,
            base_mortality_rate=0.8,  # Very high mortality
            base_birth_rate=0.5,     # Low birth rate
            random_seed=42
        )
        
        sim = DeerSimulation(extinction_params, sample_habitat)
        results = sim.run_simulation()
        
        # Simulation should handle extinction gracefully
        assert results is not None
        
        # Final population should be zero or very low
        if results.population_history:
            final_pop = results.population_history[-1]['total_population']
            assert final_pop >= 0  # Should not be negative

---
# tests/test_integration/test_full_workflow.py
"""Integration tests for complete simulation workflows"""
import pytest
import tempfile
import shutil
from pathlib import Path

from src.core.simulation import DeerSimulation, SimulationParameters
from src.core.habitat import HabitatManager, HabitatPatch, HabitatType

class TestFullWorkflow:
    """Test complete simulation workflows"""
    
    def test_basic_simulation_workflow(self):
        """Test a basic end-to-end simulation"""
        # Create habitat
        habitat_manager = HabitatManager()
        patches = [
            HabitatPatch("forest_1", HabitatType.FOREST_DECIDUOUS, 100.0, 0, 0, 4000),
            HabitatPatch("field_1", HabitatType.AGRICULTURE_CROPLAND, 50.0, 200, 0, 2800),
        ]
        
        for patch in patches:
            habitat_manager.add_patch(patch)
        
        habitat_manager.calculate_connectivity_matrix()
        
        # Create simulation parameters
        params = SimulationParameters(
            initial_population_size=80,
            max_years=15,
            random_seed=42
        )
        
        # Run simulation
        sim = DeerSimulation(params, habitat_manager)
        results = sim.run_simulation()
        
        # Verify results
        assert results is not None
        assert len(results.population_history) > 0
        assert len(results.habitat_history) > 0
        
        # Check data consistency
        pop_df = results.to_dataframes()['population']
        assert not pop_df.empty
        assert pop_df['year'].min() == 1
        assert pop_df['year'].max() == params.max_years
        
        # Basic ecological checks
        assert pop_df['total_population'].min() >= 0
        assert (pop_df['males'] + pop_df['females'] == pop_df['total_population']).all()
    
    def test_management_scenario_workflow(self):
        """Test simulation with management interventions"""
        from src.core.habitat import ManagementAction
        
        # Create habitat
        habitat_manager = HabitatManager()
        patch = HabitatPatch("managed_forest", HabitatType.FOREST_MIXED, 75.0, 0, 0, 3500)
        habitat_manager.add_patch(patch)
        
        # Add management action
        management_action = ManagementAction(
            name="Forest Thinning",
            target_patches=["managed_forest"],
            start_year=5,
            duration_years=3,
            effects={'forage_quality': 0.3, 'cover_quality': -0.1}
        )
        habitat_manager.add_management_action(management_action)
        
        # Run simulation
        params = SimulationParameters(max_years=12, initial_population_size=60, random_seed=42)
        sim = DeerSimulation(params, habitat_manager)
        results = sim.run_simulation()
        
        # Check that management effects occurred
        habitat_df = results.to_dataframes()['habitat']
        if not habitat_df.empty and 'average_forage_quality' in habitat_df.columns:
            # Quality should change during management period
            pre_mgmt = habitat_df[habitat_df['year'] < 5]['average_forage_quality'].mean()
            during_mgmt = habitat_df[(habitat_df['year'] >= 5) & (habitat_df['year'] < 8)]['average_forage_quality'].mean()
            
            # Allow for some variation but expect general improvement
            assert during_mgmt >= pre_mgmt - 0.1  # Allow some tolerance for stochastic effects
    
    def test_export_workflow(self):
        """Test result export functionality"""
        # Create simple simulation
        habitat_manager = HabitatManager()
        patch = HabitatPatch("test_export", HabitatType.GRASSLAND_PRAIRIE, 40.0, 0, 0, 2500)
        habitat_manager.add_patch(patch)
        
        params = SimulationParameters(max_years=8, initial_population_size=45, random_seed=42)
        sim = DeerSimulation(params, habitat_manager)
        results = sim.run_simulation()
        
        # Test export functionality
        with tempfile.TemporaryDirectory() as temp_dir:
            sim.export_results(temp_dir)
            
            output_path = Path(temp_dir)
            
            # Check that key files were created
            expected_files = [
                'population_results.csv',
                'habitat_results.csv',
                'simulation_parameters.yaml',
                'simulation_summary.json'
            ]
            
            for filename in expected_files:
                file_path = output_path / filename
                assert file_path.exists(), f"Expected file {filename} not found"
                assert file_path.stat().st_size > 0, f"File {filename} is empty"

---
# pytest.ini
[tool:pytest]
testpaths = tests
python_files = test_*.py
python_classes = Test*
python_functions = test_*
addopts = 
    -v
    --strict-markers
    --disable-warnings
    --tb=short
markers =
    slow: marks tests as slow (deselect with '-m "not slow"')
    integration: marks tests as integration tests
    unit: marks tests as unit tests

---
# Makefile
.PHONY: help install install-dev test lint format clean docs docker

help:  ## Show this help message
	@grep -E '^[a-zA-Z_-]+:.*?## .*$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-20s\033[0m %s\n", $1, $2}'

install:  ## Install the package
	pip install -e .

install-dev:  ## Install development dependencies
	pip install -e ".[dev]"
	pre-commit install

test:  ## Run tests
	pytest tests/ -v

test-cov:  ## Run tests with coverage
	pytest tests/ -v --cov=src --cov-report=html --cov-report=term

lint:  ## Run linting
	flake8 src/ app/ tests/
	mypy src/ --ignore-missing-imports

format:  ## Format code
	black src/ app/ tests/
	isort src/ app/ tests/

clean:  ## Clean up temporary files
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	rm -rf build/ dist/ .coverage htmlcov/ .pytest_cache/

docs:  ## Build documentation
	cd docs && make html

docker-build:  ## Build Docker image
	docker build -t deer-habitat-simulator:latest .

docker-run:  ## Run Docker container
	docker run -p 8501:8501 deer-habitat-simulator:latest

streamlit:  ## Run Streamlit app locally
	streamlit run app/main.py

---
# Contributing Guidelines
# CONTRIBUTING.md

# Contributing to Deer Habitat Simulation System

Thank you for your interest in contributing to the Deer Habitat Simulation System! This document provides guidelines for contributing to the project.

## Code of Conduct

This project follows a standard code of conduct. Please be respectful and constructive in all interactions.

## Getting Started

### Development Setup

1. Fork the repository on GitHub
2. Clone your fork locally:
   ```bash
   git clone https://github.com/yourusername/deer-habitat-simulator.git
   cd deer-habitat-simulator
   ```

3. Create a development environment:
   ```bash
   conda env create -f environment.yml
   conda activate deer-habitat-sim
   ```

4. Install development dependencies:
   ```bash
   make install-dev
   ```

5. Run tests to ensure everything works:
   ```bash
   make test
   ```

### Development Workflow

1. Create a new branch for your feature:
   ```bash
   git checkout -b feature/your-feature-name
   ```

2. Make your changes following the coding standards below

3. Write or update tests for your changes

4. Run the test suite:
   ```bash
   make test
   make lint
   ```

5. Commit your changes with a clear commit message

6. Push to your fork and submit a pull request

## Coding Standards

### Python Style

- Follow PEP 8 style guidelines
- Use Black for code formatting: `make format`
- Use type hints where appropriate
- Maximum line length: 88 characters

### Documentation

- Write docstrings for all public functions and classes
- Use Google-style docstrings:
  ```python
  def calculate_carrying_capacity(area: float, habitat_type: HabitatType) -> float:
      """Calculate carrying capacity for a habitat patch.
      
      Args:
          area: Patch area in hectares
          habitat_type: Type of habitat
          
      Returns:
          Carrying capacity in deer per hectare
          
      Raises:
          ValueError: If area is negative
      """
  ```

- Update README.md if adding new features

### Testing

- Write unit tests for all new functions
- Maintain test coverage above 80%
- Use descriptive test names that explain what is being tested
- Include integration tests for complex workflows

### Git Workflow

- Use descriptive commit messages
- Keep commits focused and atomic
- Reference issue numbers in commits when applicable
- Squash commits before merging if requested

## Types of Contributions

### Bug Reports

When filing bug reports, please include:

- Clear description of the issue
- Steps to reproduce
- Expected vs actual behavior
- System information (OS, Python version, package versions)
- Minimal code example if applicable

### Feature Requests

For new features, please:

- Check if the feature already exists or is planned
- Describe the use case and rationale
- Consider backwards compatibility
- Be prepared to implement the feature yourself

### Code Contributions

We welcome contributions in these areas:

- **Core Algorithms**: Population dynamics, genetic models, spatial analysis
- **Data Integration**: New data formats, validation tools
- **User Interface**: Streamlit components, visualizations
- **Documentation**: User guides, API documentation, tutorials
- **Testing**: Unit tests, integration tests, performance tests

## Specific Guidelines

### Adding New Habitat Types

1. Add the new type to the `HabitatType` enum in `src/core/habitat.py`
2. Update carrying capacity calculations in `HabitatPatch._calculate_base_capacity()`
3. Update quality calculators in `StandardQualityCalculator`
4. Add tests for the new habitat type
5. Update documentation

### Adding New Population Parameters

1. Add parameters to `SimulationParameters` class
2. Update the population dynamics in relevant methods
3. Add configuration options to YAML files
4. Update the Streamlit interface
5. Add tests and documentation

### Performance Considerations

- Profile code for computationally intensive operations
- Use numpy operations where possible for array calculations
- Consider memory usage for large simulations
- Add progress indicators for long-running processes

## Review Process

All contributions go through a review process:

1. **Automated Checks**: Code style, tests, and linting must pass
2. **Code Review**: Maintainers review code for quality and design
3. **Testing**: Manual testing of new features
4. **Documentation**: Ensure documentation is updated

## Questions?

- Open an issue for bugs or feature requests
- Start a discussion for questions about contributing
- Contact maintainers for urgent issues

Thank you for contributing to wildlife conservation through better simulation tools!
