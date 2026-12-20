
### Chemotaxis
#### 4G7
Bacteria length = 1 um

Problem 1: speed.
It's diffusion velocity is 1 um/s. Meaning if its motor shuts, it will diffuse at this speed. See below. 

Fix: speed of the motor $v$ is 20-30 um/s fixes this issue

![4G7_L4.png](assets/4G7_L4.png)

Problem 2: gradient sensing.
It's size is too small. Meaning, it cannot sense difference through space, instead it sense the difference through time. It needs a memory over a direction. Shallow gradient & short time -> can't sense enough things - where is the limit? 

Fix: (1) Limit minimum $t_{run} > 1s$, or $\mu_t = 1s$. (2) Hysteresis $\rightarrow t_{tumble} = 0.1s$.

Another hysteresis argument.


"And this ensures that the bacterium can't change its mind any quicker than 0.1 of a second. Otherwise, it will just switch back and forth indefinitely. And this is an engineering trick. If you've got a relay on a heating system that's controlling a high current. You do not want that thing flickering back and forth." **This is still unclear.**
https://chatgpt.com/g/g-p-6ad79117a5508191a0988eddb18a661a-bacteria/c/6b270350-f1f8-83eb-b00f-02b23e9603e9



Problem 3: Brownian drift in heading

Running at the same direction for too long, will deviate. 

Fix: limit maximum $t_{run} < 10s$

#### Mixing 2026/12/20 https://gemini.google.com/app/82e6be78dc99eb49

Conceptually, bacteria | reward system
- Exploration ≈ mixing, exploitation ≈ commitment
- Use shared/accumulated information
    ***- Accumulation can be both in space and in time***

But, it won't be a direct map-on.
- [ ] Compare bacteria sampling to the sampling part of reward system - where is it?
- [ ] Look into information pooling
- [ ] Adaptive integrate-fire in the reward system?
- [ ] 

### Motor 2026/10/11


**1. CheY-P binding**

This is a link between the two: CheY-P binding to FliM is slow, but motor switching is fast. FliM is referred to less "cooperative" than motor switching.
There is model.
![sourjik_2002_Fig_2b.png](assets/sourjik_2002_F2b.png)
Source:
V. Sourjik and H. C. Berg, “Binding of the Escherichia coli response regulator CheY to its target measured in vivo by fluorescence resonance energy transfer,” Proc. Natl. Acad. Sci. U.S.A., vol. 99, no. 20, pp. 12669–12674, Oct. 2002, doi: 10.1073/pnas.192463199.


**2. Motor switching**

Hysteresis
1. Flagellum CW/CCW doesn't only depend on motor CW/CCW. It depends on whether motor has been CW/CCW for long. Thus, the first few motor spins are absorbed, and very small motor spins are not shown in flagellum (Darnton et al, 2006).  
2. Likely: FliM and CheYp.

Source:
[1] N. C. Darnton, L. Turner, S. Rojevsky, and H. C. Berg, “On Torque and Tumbling in Swimming Escherichia coli,” J Bacteriol, vol. 189, no. 5, pp. 1756–1764, Mar. 2007, doi: 10.1128/JB.01501-06.



Flagella motor
![armitage_2024_Fig_1b.png](assets/armitage_2024_F1b.png)
Source:
J. P. Armitage, “Microbial Primer: The bacterial flagellum – how bacteria swim,” Microbiology (Reading), vol. 170, no.
1, p. 001406, Jan. 2024, doi: 10.1099/mic.0.001406.

CW and CCW energy diagram
![berg_2003_Fig_11.png](assets/berg_2003_F11.png)
Source:
H. C. Berg, “The Bacterial Rotary Motor”.

Motor state depends on other things
" Here we show that the probability of the motor rotating in the clockwise direction increases under high load, when the
motor spins slowly (at less than 50 Hz). "
Source: Bacterial flagellar switching under load

FliM is complicated
![bren_2001_Fig_1.png](assets/bren_2001_F1.png)
Source: 
A. Bren and M. Eisenbach, “Changing the direction of flagellar rotation in bacteria by modulating the ratio between the rotational states of the switch protein FliM1,” Journal of Molecular Biology, vol. 312, no. 4, pp. 699–709, Sep. 2001, doi: 10.1006/jmbi.2001.4992.



