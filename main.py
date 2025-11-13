import numpy as np
import matplotlib.pyplot as plt
import os
import random

xpoints = []  # time values
ypoints = []  # response values
best_scores = []
motor_num = 0;

# DC motor constants
m_op = 0.15
J = 0.0018
k = 0.056
Ra = 2
La = 0.002

# base DC motor constants for generating new motors
m_op_base = 0.15
J_base = 0.0018
k_base = 0.056
Ra_base = 2
La_base = 0.002

class GeneticAlgorithm:
    def __init__(self, population_size = 20, generations = 10, mutation_rate = 0.5, mutation_factor = 0.05):
        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.mutation_factor = mutation_factor
        self.population = [np.array([np.random.uniform(0, 0.1), np.random.uniform(0, 0.1), np.random.uniform(0, 0.1)]) for _ in range(population_size)]
        
    def run(self):
        if not os.path.exists(f"wyniki/wyniki_{motor_num}"): os.mkdir(f"wyniki/wyniki_{motor_num}")
        
        for generation in range(self.generations):
            scores = []
            responses = []
            
            for individual in self.population:
                time_array, response = motor_DC(*individual)
                score = fitness(time_array, response)
                scores.append((score, individual))
                responses.append((individual, time_array, response))
            
            scores.sort(key=lambda x: x[0])
            self.population = [x[1] for x in scores[:5]]

            # crossing
            while len(self.population) < self.population_size:
                p1, p2 = random.sample(self.population[:5], 2)
                child = (p1 + p2) / 2 
                self.population.append(child)
                
            # mutating
            for i in range(int(self.mutation_rate * self.population_size)):
                idx = random.randint(0, self.population_size - 1)
                gene_idx = random.randint(0, 2)
                self.population[idx][gene_idx] *= (1 + np.random.uniform(-self.mutation_factor, self.mutation_factor))
                
                self.population[idx][0] = np.clip(self.population[idx][0], 0, 0.1)   # P
                self.population[idx][1] = np.clip(self.population[idx][1], 0, 0.01)  # I
                self.population[idx][2] = np.clip(self.population[idx][2], 0, 0.01)  # D
                
                       
            i = 0
            generation_num = 0
            for indiviual, times, response in responses:
                if generation_num >= 19:
                    generation_num = 0
                plt.figure()
                plt.plot(times, response, label =f"P:{responses[generation_num][0][0]:.4f}, I:{responses[generation_num][0][1]:.4f}, D:{responses[generation_num][0][2]:.4f}, nr {i}")
                plt.axhline(1000, color='r', linestyle='--', label="Setpoint")
                plt.xlabel("Time [s]")
                plt.ylabel("Speed [RPM]")
                plt.legend()
                plt.title(f"Generation {generation}")
                plt.savefig(f"wyniki/wyniki_{motor_num}/generation_{generation}_individual{responses[generation_num][0]}_{i}.png")
                plt.close()
                generation_num += 1
                i += 1
                
            best_scores.append((scores[0][0], scores[0][1]))
                

def motor_DC(P, I, D, T=5, dt=0.001):
    predkosc = 0
    w = 0
    ia = 0
    Ua = 24
    w_dot = 0
    w_dot_prev = 0
    ia_dot = 0
    ia_dot_prev = 0
    
    dt = 0.001
    
    e = 0
    e_sum = 0
    e_last = 0
    predkosc_zadana = 1000
    
    time = np.arange(0, T, dt)
    response = np.zeros_like(time)
    
    for i in range(1, len(time)):
        # dc motor
        ia_dot = (Ua - k * w - ia * Ra)/La
        ia = ia + ((ia_dot + ia_dot_prev)/2)*dt
        ia_dot_prev=ia_dot
        w_dot=(k*ia-m_op)/J
        w=w+((w_dot+w_dot_prev)/2)*dt
        w_dot_prev=w_dot
        predkosc=w*60/(2*3.14)
        
        # pid regulator
        response[i]= predkosc
        e = predkosc_zadana - predkosc
        e_sum=e_sum + e
        
        Ua= P*e + I*e_sum + D*(e-e_last)

    return time, response


def fitness(time, response):
    # input parameters
    setpoint = 1000
    tolerance = 0.02 * setpoint  # not used ???
    max_response = np.max(response)

    # overshoot [%]
    overshoot = max(0, max_response - setpoint)
    overshoot_percent = (overshoot / setpoint) * 100

    # rise time [s] - time until achieving 90% of setpoint value
    try:
        rise_time_index = next(i for i, val in enumerate(response) if val >= 0.9 * setpoint)
        rise_time = time[rise_time_index]
    except StopIteration:
        rise_time = time[-1]

    # steady state error [RPM] - mean time in the last 10% of time
    final_segment = int(0.1 * len(response))
    steady_state_error = np.mean(np.abs(setpoint - response[-final_segment:]))

    # fitness function - lower = better
    score = (
        overshoot_percent * 0.1 +
        rise_time * 10 +
        steady_state_error * 1
    )

    return score


if __name__ == "__main__":
    if not os.path.exists("wyniki"): os.mkdir("wyniki")
    for motor_num in range(0, 24):
        ga = GeneticAlgorithm()
        ga.run()
        best_scores.sort(key=lambda x: x[0])
        dane_wyjsciowe = best_scores[0][1]  # for readability
        dane_wejsciowe = [m_op, J, k, Ra, La]
        
        with open("wejscie.txt", "a") as f:
            f.write(f"[dane wejsciowe {str(dane_wejsciowe)}]\n")

        with open("wyjscie.txt", "a") as f:
            f.write(f"[dane wyjsciowe {str(dane_wyjsciowe)}]\n")
            
        # making a multiplier for new motor constants
        multiplier = round(random.uniform(0.1, 2), 2)
        
        # nowe stale silnika
        m_op = m_op_base * multiplier
        J = J_base * multiplier
        k = k_base * multiplier
        Ra = Ra_base * multiplier
        La = La_base * multiplier
