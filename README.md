# Deer Habitat Simulator

A comprehensive population dynamics modeling system for white-tailed deer habitat management, converted from R Shiny to Python/Streamlit with advanced geospatial capabilities.

## Features

- **Population Dynamics**: Individual-based deer population modeling with genetics, age structure, and mortality
- **Habitat Analysis**: Real parcel data integration with land cover classification
- **Spatial Analysis**: Geospatial tools for habitat connectivity and edge effects
- **Interactive Interface**: Modern web-based dashboard with real-time visualization
- **Management Scenarios**: Compare different wildlife management strategies
- **Validation Framework**: Empirical data validation and model calibration

## Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/deer-habitat-simulator.git
cd deer-habitat-simulator

# Create conda environment
conda env create -f environment.yml
conda activate deer-habitat-sim

# Or use pip
pip install -r requirements.txt
```

### Running the Application

```bash
# Start the Streamlit application
streamlit run app/main.py

# Or use the development script
python -m app.main
```

Navigate to `http://localhost:8501` in your browser.

## Usage

### 1. Habitat Setup
- Upload shapefiles or use sample parcels
- Configure land cover types and forage yields
- Set carrying capacity parameters

### 2. Population Initialization
- Set initial population size and demographics
- Configure genetic parameters
- Choose age distribution patterns

### 3. Run Simulation
- Adjust simulation parameters in real-time
- Monitor population dynamics
- View live results and analysis

### 4. Analyze Results
- Population trend analysis
- Genetic diversity tracking
- Habitat impact assessment
- Export results for further analysis

## Architecture

```
deer-habitat-simulator/
├── src/core/           # Core simulation engine
├── src/geospatial/     # Spatial analysis tools
├── src/validation/     # Model validation
├── app/                # Streamlit web interface
├── config/             # Configuration files
├── data/               # Sample data and outputs
└── tests/              # Unit and integration tests
```

## Key Components

### Core Engine (`src/core/`)
- `simulation.py`: Main simulation orchestrator
- `population.py`: Individual-based population dynamics
- `genetics.py`: Genetic trait modeling
- `habitat.py`: Carrying capacity and forage dynamics
- `mortality.py`: Age and density-dependent mortality

### Geospatial Tools (`src/geospatial/`)
- `data_loader.py`: Shapefile and raster processing
- `spatial_analyzer.py`: Connectivity analysis
- `parcel_manager.py`: Real property data integration

### Web Interface (`app/`)
- `main.py`: Primary Streamlit application
- `pages/`: Individual page modules
- `components/`: Reusable UI components

## Configuration

### Simulation Parameters (`config/simulation_params.yaml`)
```yaml
mortality:
  base_mortality_rate: 0.15
  fawn_mortality_factor: 2.0
  density_dependent_strength: 1.5

reproduction:
  birth_rate_mean: 1.7
  min_breeding_age: 2

habitat:
  overgrazing_impact: 0.10
  recovery_rate: 0.05
```

### Species Parameters (`config/species_params.yaml`)
```yaml
genetics:
  max_body_weight_mean_buck: 250
  max_antler_score_mean_buck: 155
  doe_weight_factor: 0.8

development:
  weight_maturity_age_buck: 5
  antler_maturity_age_buck: 6
```

## Data Formats

### Habitat Data
- **Shapefiles**: Property boundaries with land cover attributes
- **CSV**: Tabular habitat data with acreage and type
- **GeoJSON**: Web-compatible spatial data

### Population Data
- Individual deer records with genetic and phenotypic traits
- Population history and demographic trends
- Management action records

## Validation and Calibration

The system includes comprehensive validation against empirical data:

- Population density validation using wildlife survey data
- Demographic structure comparison with field studies
- Harvest data integration for mortality calibration
- Habitat quality assessment using ecological indicators

## Development

### Adding New Features

1. **New Mortality Factors**:
   ```python
   # In src/core/mortality.py
   def disease_mortality(deer, disease_probability):
       return base_mortality * disease_factor
   ```

2. **Custom Management Actions**:
   ```python
   # In src/core/simulation.py
   def apply_management(self, action_type, parameters):
       if action_type == "supplemental_feeding":
           self.habitat.increase_carrying_capacity(parameters['boost'])
   ```

3. **New Visualizations**:
   ```python
   # In app/components/
   def create_genetic_diversity_plot(population_data):
       # Custom plotting logic
   ```

### Testing

```bash
# Run unit tests
pytest tests/test_core/

# Run integration tests
pytest tests/test_integration/

# Run all tests with coverage
pytest --cov=src tests/
```

## Model Validation

The deer population model is validated against:

- Wisconsin DNR harvest data (2015-2023)
- Population survey data from multiple counties
- Genetic diversity studies from UW-Madison
- Habitat assessment protocols from USDA

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/new-feature`)
3. Make changes and add tests
4. Submit a pull request with detailed description

### Code Style
- Follow PEP 8 for Python code
- Use type hints for function signatures
- Document functions with docstrings
- Add unit tests for new functionality

## Troubleshooting

### Common Issues

**Shapefile Upload Errors**:
```bash
# Ensure all shapefile components are uploaded
.shp, .shx, .dbf, .prj files required
```

**Memory Issues with Large Populations**:
```python
# Adjust population size or use sampling
POPULATION_LIMIT = 10000  # Reduce if needed
```

**Slow Simulation Performance**:
- Enable performance monitoring in config
- Use vectorized operations where possible
- Consider parallel processing for large simulations

### Getting Help

- Check the [User Guide](docs/user_guide.md)
- Review [API documentation](docs/api_reference.md)
- Submit issues on GitHub
- Join the [discussion forum](https://github.com/yourusername/deer-habitat-simulator/discussions)

## Citation

If you use this software in research, please cite:

```bibtex
@software{deer_habitat_simulator,
  title={Deer Habitat Simulator: Individual-based Population Dynamics Modeling},
  author={Your Name},
  year={2024},
  url={https://github.com/yourusername/deer-habitat-simulator}
}
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Acknowledgments

- Original R Shiny implementation inspiration
- Wisconsin Department of Natural Resources for data access
- University of Wisconsin-Madison Wildlife Ecology Lab
- Open source geospatial community (GDAL, Geopandas, Folium)

## Roadmap

### Version 2.1 (Q2 2024)
- [ ] Machine learning habitat classification
- [ ] Advanced genetic algorithms
- [ ] Climate change impact modeling
- [ ] Mobile-responsive interface

### Version 2.2 (Q3 2024)
- [ ] Multi-species support
- [ ] Advanced management optimization
- [ ] Real-time data integration
- [ ] API for external tools

### Version 3.0 (Q4 2024)
- [ ] Cloud deployment options
- [ ] Collaborative scenario development
- [ ] Advanced statistical analysis
- [ ] Integration with GIS platforms# deer-habitat-simulator
