sudo systemctl restart hozpitality-ai-v6
sudo systemctl restart hoz-ai-v4





# Live logs
sudo journalctl -u hozpitality-ai-v6 -f

# Latest 100 logs
sudo journalctl -u hozpitality-ai-v6 -n 100

# Recent errors
sudo journalctl -u hozpitality-ai-v6 -p err

# Logs since today
sudo journalctl -u hozpitality-ai-v6 --since today



# Live logs
sudo journalctl -u hoz-ai-v4 -f

# Latest 100 logs
sudo journalctl -u hoz-ai-v4 -n 100

# Recent errors
sudo journalctl -u hoz-ai-v4 -p err

# Logs since today
sudo journalctl -u hoz-ai-v4 --since today