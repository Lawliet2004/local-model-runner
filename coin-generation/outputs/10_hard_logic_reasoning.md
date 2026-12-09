# Three Classic Puzzles — Solutions

---

## 1. Three Switches, Three Bulbs

**Key insight:** Incandescent bulbs retain heat. Use temperature as a second signal beyond light.

**Procedure:**
1. Turn **Switch A** ON for ~5 minutes, then turn it OFF.
2. Turn **Switch B** ON and leave it ON.
3. Enter the room (one entry only).

**Identify:**
| Observation | Switch |
|---|---|
| Bulb is **lit** | **B** |
| Bulb is **off but warm** | **A** |
| Bulb is **off and cold** | **C** |

---

## 2. Bat and Ball

Let ball = $x$. Then bat = $x + 1.00$.

$$x + (x + 1.00) = 1.10 \implies 2x = 0.10 \implies x = 0.05$$

**The ball costs $0.05.** (Bat = $1.05; difference = $1.00 ✓)

---

## 3. Bridge Crossing (1, 2, 5, 10)

**Optimal sequence — total time: 26 minutes**

| Step | Crossing | Time | Torch side |
|---|---|---|---|
| 1 | **1 + 2** → | 2 min | 5, 10 |
| 2 | **1** ← | 1 min | 1, 5, 10 |
| 3 | **5 + 10** → | 10 min | 1, 2 |
| 4 | **2** ← | 2 min | 1, 2 |
| 5 | **1 + 2** → | 2 min | — |

$$2 + 1 + 10 + 2 + 2 = \boxed{26 \text{ minutes}}$$

> **Why this beats the naive approach:** Sending the two slowest together (step 3) "hides" their combined cost behind a single crossing, while the fast pair (1+2) makes cheap return trips.