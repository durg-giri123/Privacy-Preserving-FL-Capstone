import flwr as fl

def start_capstone_server():
    print("Starting Central Federated Learning Server...")
    
    # We use Federated Averaging (FedAvg) as our baseline strategy
    agg_strategy = fl.server.strategy.FedAvg(
        fraction_fit=1.0,            # Use 100% of available clients
        min_fit_clients=2,           # Require exactly 2 clients for our demo
        min_available_clients=2,     # Wait until 2 clients connect
    )

    # Start the server on localhost
    fl.server.start_server(
        server_address="127.0.0.1:8080",
        config=fl.server.ServerConfig(num_rounds=3),
        strategy=agg_strategy,
    )

if __name__ == "__main__":
    start_capstone_server()