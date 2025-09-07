"""
Logging utilities for deer habitat simulator.
Provides structured logging for debugging and monitoring.
"""

import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, Any
import json

class SimulationLogger:
    """Custom logger for deer simulation with structured output"""
    
    def __init__(self, name: str = "deer_simulation", log_level: str = "INFO", log_file: Optional[str] = None):
        self.logger = logging.getLogger(name)
        self.logger.setLevel(getattr(logging, log_level.upper()))
        
        # Clear existing handlers
        self.logger.handlers.clear()
        
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        console_handler.setFormatter(console_formatter)
        self.logger.addHandler(console_handler)
        
        # File handler if specified
        if log_file:
            log_path = Path("data/outputs") / log_file
            log_path.parent.mkdir(parents=True, exist_ok=True)
            
            file_handler = logging.FileHandler(log_path)
            file_formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s'
            )
            file_handler.setFormatter(file_formatter)
            self.logger.addHandler(file_handler)
    
    def log_simulation_start(self, parameters: Dict[str, Any]):
        """Log simulation initialization"""
        self.logger.info(f"Starting simulation with parameters: {json.dumps(parameters, indent=2)}")
    
    def log_simulation_step(self, year: int, population_stats: Dict[str, Any], carrying_capacity: float):
        """Log individual simulation step"""
        self.logger.debug(f"Year {year}: Population={population_stats['total_alive']}, K={carrying_capacity:.1f}")
    
    def log_population_event(self, year: int, event_type: str, details: Dict[str, Any]):
        """Log significant population events"""
        self.logger.info(f"Year {year} - {event_type}: {json.dumps(details)}")
    
    def log_error(self, error: Exception, context: str = ""):
        """Log errors with context"""
        self.logger.error(f"Error in {context}: {str(error)}", exc_info=True)
    
    def log_warning(self, message: str, data: Optional[Dict[str, Any]] = None):
        """Log warnings with optional data"""
        if data:
            self.logger.warning(f"{message}: {json.dumps(data)}")
        else:
            self.logger.warning(message)
    
    def log_habitat_change(self, year: int, old_k: float, new_k: float, reason: str):
        """Log carrying capacity changes"""
        change = new_k - old_k
        self.logger.info(f"Year {year}: Carrying capacity changed by {change:.1f} ({reason})")
    
    def log_extinction_event(self, year: int, final_stats: Dict[str, Any]):
        """Log population extinction"""
        self.logger.warning(f"Population extinction in year {year}: {json.dumps(final_stats)}")


def create_simulation_logger(simulation_id: str = None) -> SimulationLogger:
    """Create a logger instance for a simulation run"""
    if simulation_id is None:
        simulation_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    log_filename = f"simulation_{simulation_id}.log"
    return SimulationLogger(
        name=f"simulation_{simulation_id}",
        log_file=log_filename
    )


def log_performance_metrics(func):
    """Decorator to log performance metrics of functions"""
    def wrapper(*args, **kwargs):
        import time
        logger = logging.getLogger("performance")
        
        start_time = time.time()
        try:
            result = func(*args, **kwargs)
            end_time = time.time()
            duration = end_time - start_time
            logger.info(f"{func.__name__} completed in {duration:.3f} seconds")
            return result
        except Exception as e:
            end_time = time.time()
            duration = end_time - start_time
            logger.error(f"{func.__name__} failed after {duration:.3f} seconds: {str(e)}")
            raise
    
    return wrapper


class EventLogger:
    """Logger for tracking specific simulation events"""
    
    def __init__(self):
        self.events = []
    
    def log_birth(self, year: int, mother_id: int, fawn_id: int, fawn_sex: str):
        """Log birth event"""
        self.events.append({
            'year': year,
            'event_type': 'birth',
            'mother_id': mother_id,
            'fawn_id': fawn_id,
            'fawn_sex': fawn_sex,
            'timestamp': datetime.now().isoformat()
        })
    
    def log_death(self, year: int, deer_id: int, cause: str, age: int, sex: str):
        """Log death event"""
        self.events.append({
            'year': year,
            'event_type': 'death',
            'deer_id': deer_id,
            'cause': cause,
            'age': age,
            'sex': sex,
            'timestamp': datetime.now().isoformat()
        })
    
    def log_management_action(self, year: int, action_type: str, details: Dict[str, Any]):
        """Log management intervention"""
        self.events.append({
            'year': year,
            'event_type': 'management',
            'action_type': action_type,
            'details': details,
            'timestamp': datetime.now().isoformat()
        })
    
    def get_events_by_year(self, year: int) -> list:
        """Get all events for specific year"""
        return [event for event in self.events if event['year'] == year]
    
    def get_events_by_type(self, event_type: str) -> list:
        """Get all events of specific type"""
        return [event for event in self.events if event['event_type'] == event_type]
    
    def export_events(self, filepath: str):
        """Export events to JSON file"""
        output_path = Path("data/outputs") / filepath
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(self.events, f, indent=2)
    
    def clear_events(self):
        """Clear all logged events"""
        self.events.clear()


if __name__ == "__main__":
    # Example usage
    logger = create_simulation_logger("test_run")
    
    logger.log_simulation_start({
        'initial_population': 50,
        'habitat_acres': 1000,
        'simulation_years': 20
    })
    
    logger.log_population_event(1, "birth", {
        'mother_id': 123,
        'num_fawns': 2,
        'location': 'forest_section_A'
    })
