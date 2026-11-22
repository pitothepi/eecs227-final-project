in this repo, I would like to do a class project for eecs221 at berkeley. the overall goal is to compare the jacobian inverse kinematics I learned about in eecs206 to a simulation-learned RL policy doing the same thing (delta to desired pose -> joint space movement mapping). I am highly interested in this but under severe time constraints this semsester, so I want to keep a small scope, clean, simple repo as much as possible

i am running this under WSL2 in windows for ARM with an nvidia spark chip, so I should have reasonable horsepower for the training and simulation. I want to deploy to a real lerobot so101. I am aware of the serial device limitations with wsl2; so far, in running the arm, it's worked quite well apart from some ~200ms jitter in serial comms, which may be of interest when training the policy for sim-2-real transfer. i know the arm is 5dof so we'll have a lil work to do there 

my RL background is pretty weak (i took intro to ml this semester, although i built a pretty impressive full-stack autonomous drone project to do shipboard landing with yolo and ros previously), so im a bit in over my head. i plan on leaning on you pretty hard to get this working, particularly on the RL policy and training side


for implementation, I have a couple ideas:
1) "Pure python": use the lerobot serial driver to talk to the arm, everything else bespoke. We'd probably have a series of apps: one for teleoperating the arm with an xbox controller using either the leaarned or classical controller, and one to maybe trace out shapes in the air (following predefined pose trajectories). Common interface to real arm or simulation (with perhaps a nice visualization when in sim). There would be no ipc: everything runs in one app using reusable classes for interfacing to the arm, the xbox controller, the policy, the ik solver, etc. conceptually similar to ros nodes and a bringup file, but simpler 

that being said, we could also 2): just use ros. deployment arguably easier, but I know the training will talk to the simulator directly, so if we're already building that plubling, maybe we should just go bespoke. I already have ros and moveit working with the arm, so thats nice 

3) use some other framework that i dont know about that makes this easier 


what are your thoughts? both on the best path forward based on what ive said, and on any bad ideas ive expressed or other things we should do. im all ears