Log extractor agent 

You are given a composite well logs file. From this file, extract the following curves:

TVD (True Vertical Depth)
Densitiy Log
Sonic Log
Restitivity
Present the results in a plot.

Report any changes in resolution.
Use the caliper and the density correction to identify data quality issues.
If you see any quality issues report them as a json format:

{issue:
name: XXXXx
descripotion: XXX }

If well tops are available, try to extract them from the given file.
If no document is provided, use internet search to try to get the information from the NPD Factpages.
Use the well tops (lithostratigraphy) also in the plot.

Depths should always be reported and displayed in TVD MSL. The wellbore path will be provided in another file. Use the minimum curvature methodology to get TVD from the wellbore path file.



Resampling methodology 

target_wellbore: NO 30/7-2
target_formation: Hordaland Gp.

For a given wellbore resample the other wellbores composite logs so that the thickness for the assigned formation is the same as {target_formation} in {target_wellbore}. This means, for thicker formations downsample the thickness to make sure the top and the bottom {target_formation} in the wellbore are the same as those in the {target_wellbore}. In case they are thinner, you will need to interpolate to "up-sample" that thickness. Again top and bottom for {target_formation} should match. 

