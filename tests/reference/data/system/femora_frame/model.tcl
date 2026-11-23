
#   ╔══════════════════════════════════════════════════════════╗
#   ║                                                          ║
#   ║   ███████╗███████╗███╗   ███╗ ██████╗ ██████╗  █████╗    ║
#   ║   ██╔════╝██╔════╝████╗ ████║██╔═══██╗██╔══██╗██╔══██╗   ║
#   ║   █████╗  █████╗  ██╔████╔██║██║   ██║██████╔╝███████║   ║
#   ║   ██╔══╝  ██╔══╝  ██║╚██╔╝██║██║   ██║██╔══██╗██╔══██║   ║
#   ║   ██║     ███████╗██║ ╚═╝ ██║╚██████╔╝██║  ██║██║  ██║   ║
#   ║   ╚═╝     ╚══════╝╚═╝     ╚═╝ ╚═════╝ ╚═╝  ╚═╝╚═╝  ╚═╝   ║
#   ║══════════════════════════════════════════════════════════║
#   ║            Soil-Structure Interaction Analysis           ║
#   ║             Femora Tcl Export                            ║
#   ║             Developers: Amin Pakzad, Pedro Arduino       ║
#   ║             License: MIT                                 ║
#   ║             Required MPI processes: 1                    ║
#   ║══════════════════════════════════════════════════════════║
#   ╚══════════════════════════════════════════════════════════╝
wipe
set pid [getPID]
set np [getNP]
set FEMORA_REQUIRED_NP 1
if {$np != $FEMORA_REQUIRED_NP} {
	if {$pid == 0} {
		puts "ERROR: This model requires $FEMORA_REQUIRED_NP MPI processes, but OpenSees is running with $np."
		puts "Please re-run with: mpiexec/mpirun -np $FEMORA_REQUIRED_NP OpenSeesMP <script.tcl>"
	}
	exit 2
}
model BasicBuilder -ndm 3
if {$pid == 0} {file mkdir results} 

# Helper functions ======================================
proc getFemoraMax {type} {
	set local_max -1.e8
	if {$type == "eleTag"} {
		set Tags [getEleTags]
	} elseif {$type == "nodeTag"} {
		set Tags [getNodeTags]
	} else {
		puts "Unknown type $type"
		return -1
	}
	# set Tags [getNodeTags]
	foreach tag $Tags {
		if {$tag > $local_max} {
			set local_max $tag
		}
	}
	# send the max ele tag form each pid to the master
	if {$::pid == 0} {
		for {set i 1 } {$i < $::np} {incr i 1} { 
			recv -pid $i ANY maxTag
			if {$maxTag > $local_max} {
				set local_max $maxTag
			}
		}
	} else {
		send -pid 0 "$local_max"
	}

	# now send the max ele tag to all pids
	if {$::pid == 0} {
		for {set i 1 } {$i < $::np} {incr i 1} { 
			send -pid $i $local_max
		}
		set global_max $local_max
	} else {
		recv -pid 0 ANY global_max
	}
	return $global_max
}


# Mesh Bounds ======================================
set X_MIN 0.0
set X_MAX 24.0
set Y_MIN 0.0
set Y_MAX 24.0
set Z_MIN 0.0
set Z_MAX 18.0

# Materials ======================================
uniaxialMaterial Steel01 1 150000.0 200000000.0 0.01; # steel

# Transformations ======================================
geomTransf Linear 1 1.0 0.0 0.0; # CBF_Column_Transf_X
geomTransf Linear 2 0.0 1.0 0.0; # CBF_Column_Transf_Y
geomTransf Linear 3 0.0 0.0 1.0; # CBF_Beam_Transf_X
geomTransf Linear 4 0.0 0.0 1.0; # CBF_Beam_Transf_Y

# Sections ======================================
section Fiber 1 -GJ 1.0 {
    fiber 0.0 0.0 0.006709664 1
}; # steel_concentrically_braced_frame_3d_brace_axial
section Fiber 2 -GJ 129.99227599494688 {
    patch rect 1 12 4 -0.18414999999999998 -0.17779999999999999 0.18414999999999998 -0.159766
    patch rect 1 12 4 -0.18414999999999998 0.159766 0.18414999999999998 0.17779999999999999
    patch rect 1 4 16 -0.005588 -0.159766 0.005588 0.159766
}; # steel_concentrically_braced_frame_3d_Column_X_W14X90_fiber
section Fiber 3 -GJ 129.99227599494688 {
    patch rect 1 12 4 -0.18414999999999998 -0.17779999999999999 0.18414999999999998 -0.159766
    patch rect 1 12 4 -0.18414999999999998 0.159766 0.18414999999999998 0.17779999999999999
    patch rect 1 4 16 -0.005588 -0.159766 0.005588 0.159766
}; # steel_concentrically_braced_frame_3d_Column_Y_W14X90_fiber
section Fiber 4 -GJ 16.201007796414565 {
    patch rect 1 12 4 -0.07619999999999999 -0.22479 0.07619999999999999 -0.213995
    patch rect 1 12 4 -0.07619999999999999 0.213995 0.07619999999999999 0.22479
    patch rect 1 4 16 -0.0038099999999999996 -0.213995 0.0038099999999999996 0.213995
}; # steel_concentrically_braced_frame_3d_Beam_X_W18X35_fiber
section Fiber 5 -GJ 16.201007796414565 {
    patch rect 1 12 4 -0.07619999999999999 -0.22479 0.07619999999999999 -0.213995
    patch rect 1 12 4 -0.07619999999999999 0.213995 0.07619999999999999 0.22479
    patch rect 1 4 16 -0.0038099999999999996 -0.213995 0.0038099999999999996 0.213995
}; # steel_concentrically_braced_frame_3d_Beam_Y_W18X35_fiber

# Nodes & Elements ======================================
if {$pid ==0} {
	node 1 0.0 0.0 0.0 -ndf 6
	node 2 0.0 0.0 4.0 -ndf 6
	element nonlinearBeamColumn 1 1 2 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 3 0.0 8.0 0.0 -ndf 6
	node 4 0.0 8.0 4.0 -ndf 6
	element nonlinearBeamColumn 2 3 4 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 5 0.0 16.0 0.0 -ndf 6
	node 6 0.0 16.0 4.0 -ndf 6
	element nonlinearBeamColumn 3 5 6 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 7 0.0 24.0 0.0 -ndf 6
	node 8 0.0 24.0 4.0 -ndf 6
	element nonlinearBeamColumn 4 7 8 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 9 8.0 0.0 0.0 -ndf 6
	node 10 8.0 0.0 4.0 -ndf 6
	element nonlinearBeamColumn 5 9 10 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 11 8.0 8.0 0.0 -ndf 6
	node 12 8.0 8.0 4.0 -ndf 6
	element nonlinearBeamColumn 6 11 12 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 13 8.0 16.0 0.0 -ndf 6
	node 14 8.0 16.0 4.0 -ndf 6
	element nonlinearBeamColumn 7 13 14 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 15 8.0 24.0 0.0 -ndf 6
	node 16 8.0 24.0 4.0 -ndf 6
	element nonlinearBeamColumn 8 15 16 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 17 16.0 0.0 0.0 -ndf 6
	node 18 16.0 0.0 4.0 -ndf 6
	element nonlinearBeamColumn 9 17 18 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 19 16.0 8.0 0.0 -ndf 6
	node 20 16.0 8.0 4.0 -ndf 6
	element nonlinearBeamColumn 10 19 20 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 21 16.0 16.0 0.0 -ndf 6
	node 22 16.0 16.0 4.0 -ndf 6
	element nonlinearBeamColumn 11 21 22 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 23 16.0 24.0 0.0 -ndf 6
	node 24 16.0 24.0 4.0 -ndf 6
	element nonlinearBeamColumn 12 23 24 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 25 24.0 0.0 0.0 -ndf 6
	node 26 24.0 0.0 4.0 -ndf 6
	element nonlinearBeamColumn 13 25 26 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 27 24.0 8.0 0.0 -ndf 6
	node 28 24.0 8.0 4.0 -ndf 6
	element nonlinearBeamColumn 14 27 28 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 29 24.0 16.0 0.0 -ndf 6
	node 30 24.0 16.0 4.0 -ndf 6
	element nonlinearBeamColumn 15 29 30 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 31 24.0 24.0 0.0 -ndf 6
	node 32 24.0 24.0 4.0 -ndf 6
	element nonlinearBeamColumn 16 31 32 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 33 0.0 0.0 7.5 -ndf 6
	element nonlinearBeamColumn 17 2 33 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 34 0.0 8.0 7.5 -ndf 6
	element nonlinearBeamColumn 18 4 34 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 35 0.0 16.0 7.5 -ndf 6
	element nonlinearBeamColumn 19 6 35 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 36 0.0 24.0 7.5 -ndf 6
	element nonlinearBeamColumn 20 8 36 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 37 8.0 0.0 7.5 -ndf 6
	element nonlinearBeamColumn 21 10 37 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 38 8.0 8.0 7.5 -ndf 6
	element nonlinearBeamColumn 22 12 38 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 39 8.0 16.0 7.5 -ndf 6
	element nonlinearBeamColumn 23 14 39 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 40 8.0 24.0 7.5 -ndf 6
	element nonlinearBeamColumn 24 16 40 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 41 16.0 0.0 7.5 -ndf 6
	element nonlinearBeamColumn 25 18 41 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 42 16.0 8.0 7.5 -ndf 6
	element nonlinearBeamColumn 26 20 42 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 43 16.0 16.0 7.5 -ndf 6
	element nonlinearBeamColumn 27 22 43 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 44 16.0 24.0 7.5 -ndf 6
	element nonlinearBeamColumn 28 24 44 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 45 24.0 0.0 7.5 -ndf 6
	element nonlinearBeamColumn 29 26 45 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 46 24.0 8.0 7.5 -ndf 6
	element nonlinearBeamColumn 30 28 46 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 47 24.0 16.0 7.5 -ndf 6
	element nonlinearBeamColumn 31 30 47 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 48 24.0 24.0 7.5 -ndf 6
	element nonlinearBeamColumn 32 32 48 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 49 0.0 0.0 11.0 -ndf 6
	element nonlinearBeamColumn 33 33 49 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 50 0.0 8.0 11.0 -ndf 6
	element nonlinearBeamColumn 34 34 50 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 51 0.0 16.0 11.0 -ndf 6
	element nonlinearBeamColumn 35 35 51 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 52 0.0 24.0 11.0 -ndf 6
	element nonlinearBeamColumn 36 36 52 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 53 8.0 0.0 11.0 -ndf 6
	element nonlinearBeamColumn 37 37 53 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 54 8.0 8.0 11.0 -ndf 6
	element nonlinearBeamColumn 38 38 54 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 55 8.0 16.0 11.0 -ndf 6
	element nonlinearBeamColumn 39 39 55 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 56 8.0 24.0 11.0 -ndf 6
	element nonlinearBeamColumn 40 40 56 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 57 16.0 0.0 11.0 -ndf 6
	element nonlinearBeamColumn 41 41 57 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 58 16.0 8.0 11.0 -ndf 6
	element nonlinearBeamColumn 42 42 58 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 59 16.0 16.0 11.0 -ndf 6
	element nonlinearBeamColumn 43 43 59 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 60 16.0 24.0 11.0 -ndf 6
	element nonlinearBeamColumn 44 44 60 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 61 24.0 0.0 11.0 -ndf 6
	element nonlinearBeamColumn 45 45 61 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 62 24.0 8.0 11.0 -ndf 6
	element nonlinearBeamColumn 46 46 62 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 63 24.0 16.0 11.0 -ndf 6
	element nonlinearBeamColumn 47 47 63 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 64 24.0 24.0 11.0 -ndf 6
	element nonlinearBeamColumn 48 48 64 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 65 0.0 0.0 14.5 -ndf 6
	element nonlinearBeamColumn 49 49 65 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 66 0.0 8.0 14.5 -ndf 6
	element nonlinearBeamColumn 50 50 66 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 67 0.0 16.0 14.5 -ndf 6
	element nonlinearBeamColumn 51 51 67 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 68 0.0 24.0 14.5 -ndf 6
	element nonlinearBeamColumn 52 52 68 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 69 8.0 0.0 14.5 -ndf 6
	element nonlinearBeamColumn 53 53 69 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 70 8.0 8.0 14.5 -ndf 6
	element nonlinearBeamColumn 54 54 70 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 71 8.0 16.0 14.5 -ndf 6
	element nonlinearBeamColumn 55 55 71 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 72 8.0 24.0 14.5 -ndf 6
	element nonlinearBeamColumn 56 56 72 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 73 16.0 0.0 14.5 -ndf 6
	element nonlinearBeamColumn 57 57 73 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 74 16.0 8.0 14.5 -ndf 6
	element nonlinearBeamColumn 58 58 74 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 75 16.0 16.0 14.5 -ndf 6
	element nonlinearBeamColumn 59 59 75 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 76 16.0 24.0 14.5 -ndf 6
	element nonlinearBeamColumn 60 60 76 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 77 24.0 0.0 14.5 -ndf 6
	element nonlinearBeamColumn 61 61 77 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 78 24.0 8.0 14.5 -ndf 6
	element nonlinearBeamColumn 62 62 78 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 79 24.0 16.0 14.5 -ndf 6
	element nonlinearBeamColumn 63 63 79 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 80 24.0 24.0 14.5 -ndf 6
	element nonlinearBeamColumn 64 64 80 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 81 0.0 0.0 18.0 -ndf 6
	element nonlinearBeamColumn 65 65 81 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 82 0.0 8.0 18.0 -ndf 6
	element nonlinearBeamColumn 66 66 82 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 83 0.0 16.0 18.0 -ndf 6
	element nonlinearBeamColumn 67 67 83 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 84 0.0 24.0 18.0 -ndf 6
	element nonlinearBeamColumn 68 68 84 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 85 8.0 0.0 18.0 -ndf 6
	element nonlinearBeamColumn 69 69 85 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 86 8.0 8.0 18.0 -ndf 6
	element nonlinearBeamColumn 70 70 86 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 87 8.0 16.0 18.0 -ndf 6
	element nonlinearBeamColumn 71 71 87 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 88 8.0 24.0 18.0 -ndf 6
	element nonlinearBeamColumn 72 72 88 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 89 16.0 0.0 18.0 -ndf 6
	element nonlinearBeamColumn 73 73 89 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 90 16.0 8.0 18.0 -ndf 6
	element nonlinearBeamColumn 74 74 90 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 91 16.0 16.0 18.0 -ndf 6
	element nonlinearBeamColumn 75 75 91 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 92 16.0 24.0 18.0 -ndf 6
	element nonlinearBeamColumn 76 76 92 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 93 24.0 0.0 18.0 -ndf 6
	element nonlinearBeamColumn 77 77 93 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	node 94 24.0 8.0 18.0 -ndf 6
	element nonlinearBeamColumn 78 78 94 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 95 24.0 16.0 18.0 -ndf 6
	element nonlinearBeamColumn 79 79 95 5 3 2 -iter 10 1e-12
}
if {$pid ==0} {
	node 96 24.0 24.0 18.0 -ndf 6
	element nonlinearBeamColumn 80 80 96 5 2 1 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 81 2 10 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 82 10 18 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 83 18 26 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 84 4 12 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 85 12 20 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 86 20 28 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 87 6 14 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 88 14 22 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 89 22 30 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 90 8 16 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 91 16 24 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 92 24 32 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 93 2 4 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 94 4 6 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 95 6 8 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 96 10 12 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 97 12 14 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 98 14 16 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 99 18 20 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 100 20 22 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 101 22 24 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 102 26 28 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 103 28 30 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 104 30 32 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 105 33 37 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 106 37 41 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 107 41 45 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 108 34 38 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 109 38 42 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 110 42 46 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 111 35 39 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 112 39 43 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 113 43 47 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 114 36 40 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 115 40 44 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 116 44 48 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 117 33 34 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 118 34 35 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 119 35 36 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 120 37 38 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 121 38 39 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 122 39 40 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 123 41 42 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 124 42 43 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 125 43 44 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 126 45 46 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 127 46 47 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 128 47 48 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 129 49 53 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 130 53 57 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 131 57 61 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 132 50 54 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 133 54 58 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 134 58 62 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 135 51 55 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 136 55 59 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 137 59 63 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 138 52 56 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 139 56 60 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 140 60 64 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 141 49 50 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 142 50 51 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 143 51 52 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 144 53 54 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 145 54 55 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 146 55 56 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 147 57 58 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 148 58 59 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 149 59 60 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 150 61 62 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 151 62 63 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 152 63 64 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 153 65 69 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 154 69 73 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 155 73 77 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 156 66 70 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 157 70 74 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 158 74 78 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 159 67 71 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 160 71 75 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 161 75 79 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 162 68 72 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 163 72 76 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 164 76 80 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 165 65 66 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 166 66 67 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 167 67 68 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 168 69 70 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 169 70 71 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 170 71 72 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 171 73 74 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 172 74 75 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 173 75 76 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 174 77 78 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 175 78 79 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 176 79 80 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 177 81 85 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 178 85 89 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 179 89 93 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 180 82 86 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 181 86 90 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 182 90 94 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 183 83 87 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 184 87 91 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 185 91 95 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 186 84 88 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 187 88 92 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 188 92 96 5 4 3 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 189 81 82 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 190 82 83 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 191 83 84 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 192 85 86 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 193 86 87 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 194 87 88 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 195 89 90 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 196 90 91 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 197 91 92 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 198 93 94 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 199 94 95 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element nonlinearBeamColumn 200 95 96 5 5 4 -iter 10 1e-12
}
if {$pid ==0} {
	element trussSection 201 9 18 1
}
if {$pid ==0} {
	element trussSection 202 17 10 1
}
if {$pid ==0} {
	element trussSection 203 15 24 1
}
if {$pid ==0} {
	element trussSection 204 23 16 1
}
if {$pid ==0} {
	element trussSection 205 3 6 1
}
if {$pid ==0} {
	element trussSection 206 5 4 1
}
if {$pid ==0} {
	element trussSection 207 27 30 1
}
if {$pid ==0} {
	element trussSection 208 29 28 1
}
if {$pid ==0} {
	element trussSection 209 10 41 1
}
if {$pid ==0} {
	element trussSection 210 18 37 1
}
if {$pid ==0} {
	element trussSection 211 16 44 1
}
if {$pid ==0} {
	element trussSection 212 24 40 1
}
if {$pid ==0} {
	element trussSection 213 4 35 1
}
if {$pid ==0} {
	element trussSection 214 6 34 1
}
if {$pid ==0} {
	element trussSection 215 28 47 1
}
if {$pid ==0} {
	element trussSection 216 30 46 1
}
if {$pid ==0} {
	element trussSection 217 37 57 1
}
if {$pid ==0} {
	element trussSection 218 41 53 1
}
if {$pid ==0} {
	element trussSection 219 40 60 1
}
if {$pid ==0} {
	element trussSection 220 44 56 1
}
if {$pid ==0} {
	element trussSection 221 34 51 1
}
if {$pid ==0} {
	element trussSection 222 35 50 1
}
if {$pid ==0} {
	element trussSection 223 46 63 1
}
if {$pid ==0} {
	element trussSection 224 47 62 1
}
if {$pid ==0} {
	element trussSection 225 53 73 1
}
if {$pid ==0} {
	element trussSection 226 57 69 1
}
if {$pid ==0} {
	element trussSection 227 56 76 1
}
if {$pid ==0} {
	element trussSection 228 60 72 1
}
if {$pid ==0} {
	element trussSection 229 50 67 1
}
if {$pid ==0} {
	element trussSection 230 51 66 1
}
if {$pid ==0} {
	element trussSection 231 62 79 1
}
if {$pid ==0} {
	element trussSection 232 63 78 1
}
if {$pid ==0} {
	element trussSection 233 69 89 1
}
if {$pid ==0} {
	element trussSection 234 73 85 1
}
if {$pid ==0} {
	element trussSection 235 72 92 1
}
if {$pid ==0} {
	element trussSection 236 76 88 1
}
if {$pid ==0} {
	element trussSection 237 66 83 1
}
if {$pid ==0} {
	element trussSection 238 67 82 1
}
if {$pid ==0} {
	element trussSection 239 78 95 1
}
if {$pid ==0} {
	element trussSection 240 79 94 1
}
if {$pid ==0} {
	node 97 12.0 12.0 4.0 -ndf 6
	# GhostNode Element number 241 nodes(97) with 6 DOFs - no structural element generated
}
if {$pid ==0} {
	node 98 12.0 12.0 7.5 -ndf 6
	# GhostNode Element number 242 nodes(98) with 6 DOFs - no structural element generated
}
if {$pid ==0} {
	node 99 12.0 12.0 11.0 -ndf 6
	# GhostNode Element number 243 nodes(99) with 6 DOFs - no structural element generated
}
if {$pid ==0} {
	node 100 12.0 12.0 14.5 -ndf 6
	# GhostNode Element number 244 nodes(100) with 6 DOFs - no structural element generated
}
if {$pid ==0} {
	node 101 12.0 12.0 18.0 -ndf 6
	# GhostNode Element number 245 nodes(101) with 6 DOFs - no structural element generated
}

# Nodal masses ======================================
if {$pid ==0} {
	mass 1 0.26841882 0.26841882 0.26841882 0.0023656096 0.0065282984 0.008893908
	mass 2 0.92060053 0.92060053 0.92060053 0.017966544 0.025771586 0.01707601
	mass 3 0.5039701 0.5039701 0.5039701 0.0038268426 0.009450764 0.010355141
	mass 4 1.5947737 1.5947737 1.5947737 0.027519882 0.038412698 0.020163784
	mass 5 0.5039701 0.5039701 0.5039701 0.0038268426 0.009450764 0.010355141
	mass 6 1.5947737 1.5947737 1.5947737 0.027519882 0.038412698 0.020163784
	mass 7 0.26841882 0.26841882 0.26841882 0.0023656096 0.0065282984 0.008893908
	mass 8 0.92060053 0.92060053 0.92060053 0.017966544 0.025771586 0.01707601
	mass 9 0.5039701 0.5039701 0.5039701 0.0052880757 0.007989531 0.010355141
	mass 10 1.5947737 1.5947737 1.5947737 0.030607654 0.035324924 0.020163784
	mass 11 0.26841882 0.26841882 0.26841882 0.0023656096 0.0065282984 0.008893908
	mass 12 1.3379158 1.3379158 1.3379158 0.031497568 0.03930261 0.017475942
	mass 13 0.26841882 0.26841882 0.26841882 0.0023656096 0.0065282984 0.008893908
	mass 14 1.3379158 1.3379158 1.3379158 0.031497568 0.03930261 0.017475942
	mass 15 0.5039701 0.5039701 0.5039701 0.0052880757 0.007989531 0.010355141
	mass 16 1.5947737 1.5947737 1.5947737 0.030607654 0.035324924 0.020163784
	mass 17 0.5039701 0.5039701 0.5039701 0.0052880757 0.007989531 0.010355141
	mass 18 1.5947737 1.5947737 1.5947737 0.030607654 0.035324924 0.020163784
	mass 19 0.26841882 0.26841882 0.26841882 0.0023656096 0.0065282984 0.008893908
	mass 20 1.3379158 1.3379158 1.3379158 0.031497568 0.03930261 0.017475942
	mass 21 0.26841882 0.26841882 0.26841882 0.0023656096 0.0065282984 0.008893908
	mass 22 1.3379158 1.3379158 1.3379158 0.031497568 0.03930261 0.017475942
	mass 23 0.5039701 0.5039701 0.5039701 0.0052880757 0.007989531 0.010355141
	mass 24 1.5947737 1.5947737 1.5947737 0.030607654 0.035324924 0.020163784
	mass 25 0.26841882 0.26841882 0.26841882 0.0023656096 0.0065282984 0.008893908
	mass 26 0.92060053 0.92060053 0.92060053 0.017966544 0.025771586 0.01707601
	mass 27 0.5039701 0.5039701 0.5039701 0.0038268426 0.009450764 0.010355141
	mass 28 1.5947737 1.5947737 1.5947737 0.027519882 0.038412698 0.020163784
	mass 29 0.5039701 0.5039701 0.5039701 0.0038268426 0.009450764 0.010355141
	mass 30 1.5947737 1.5947737 1.5947737 0.027519882 0.038412698 0.020163784
	mass 31 0.26841882 0.26841882 0.26841882 0.0023656096 0.0065282984 0.008893908
	mass 32 0.92060053 0.92060053 0.92060053 0.017966544 0.025771586 0.01707601
	mass 33 0.88704824 0.88704824 0.88704824 0.017670842 0.024955548 0.015964272
	mass 34 1.5556344 1.5556344 1.5556344 0.02718952 0.037527338 0.019017385
	mass 35 1.5556344 1.5556344 1.5556344 0.02718952 0.037527338 0.019017385
	mass 36 0.88704824 0.88704824 0.88704824 0.017670842 0.024955548 0.015964272
	mass 37 1.5556344 1.5556344 1.5556344 0.030242637 0.034474224 0.019017385
	mass 38 1.3043635 1.3043635 1.3043635 0.031201867 0.03848657 0.016364204
	mass 39 1.3043635 1.3043635 1.3043635 0.031201867 0.03848657 0.016364204
	mass 40 1.5556344 1.5556344 1.5556344 0.030242637 0.034474224 0.019017385
	mass 41 1.5556344 1.5556344 1.5556344 0.030242637 0.034474224 0.019017385
	mass 42 1.3043635 1.3043635 1.3043635 0.031201867 0.03848657 0.016364204
	mass 43 1.3043635 1.3043635 1.3043635 0.031201867 0.03848657 0.016364204
	mass 44 1.5556344 1.5556344 1.5556344 0.030242637 0.034474224 0.019017385
	mass 45 0.88704824 0.88704824 0.88704824 0.017670842 0.024955548 0.015964272
	mass 46 1.5556344 1.5556344 1.5556344 0.02718952 0.037527338 0.019017385
	mass 47 1.5556344 1.5556344 1.5556344 0.02718952 0.037527338 0.019017385
	mass 48 0.88704824 0.88704824 0.88704824 0.017670842 0.024955548 0.015964272
	mass 49 0.88704824 0.88704824 0.88704824 0.017670842 0.024955548 0.015964272
	mass 50 1.5556344 1.5556344 1.5556344 0.02718952 0.037527338 0.019017385
	mass 51 1.5556344 1.5556344 1.5556344 0.02718952 0.037527338 0.019017385
	mass 52 0.88704824 0.88704824 0.88704824 0.017670842 0.024955548 0.015964272
	mass 53 1.5556344 1.5556344 1.5556344 0.030242637 0.034474224 0.019017385
	mass 54 1.3043635 1.3043635 1.3043635 0.031201867 0.03848657 0.016364204
	mass 55 1.3043635 1.3043635 1.3043635 0.031201867 0.03848657 0.016364204
	mass 56 1.5556344 1.5556344 1.5556344 0.030242637 0.034474224 0.019017385
	mass 57 1.5556344 1.5556344 1.5556344 0.030242637 0.034474224 0.019017385
	mass 58 1.3043635 1.3043635 1.3043635 0.031201867 0.03848657 0.016364204
	mass 59 1.3043635 1.3043635 1.3043635 0.031201867 0.03848657 0.016364204
	mass 60 1.5556344 1.5556344 1.5556344 0.030242637 0.034474224 0.019017385
	mass 61 0.88704824 0.88704824 0.88704824 0.017670842 0.024955548 0.015964272
	mass 62 1.5556344 1.5556344 1.5556344 0.02718952 0.037527338 0.019017385
	mass 63 1.5556344 1.5556344 1.5556344 0.02718952 0.037527338 0.019017385
	mass 64 0.88704824 0.88704824 0.88704824 0.017670842 0.024955548 0.015964272
	mass 65 0.88704824 0.88704824 0.88704824 0.017670842 0.024955548 0.015964272
	mass 66 1.5556344 1.5556344 1.5556344 0.02718952 0.037527338 0.019017385
	mass 67 1.5556344 1.5556344 1.5556344 0.02718952 0.037527338 0.019017385
	mass 68 0.88704824 0.88704824 0.88704824 0.017670842 0.024955548 0.015964272
	mass 69 1.5556344 1.5556344 1.5556344 0.030242637 0.034474224 0.019017385
	mass 70 1.3043635 1.3043635 1.3043635 0.031201867 0.03848657 0.016364204
	mass 71 1.3043635 1.3043635 1.3043635 0.031201867 0.03848657 0.016364204
	mass 72 1.5556344 1.5556344 1.5556344 0.030242637 0.034474224 0.019017385
	mass 73 1.5556344 1.5556344 1.5556344 0.030242637 0.034474224 0.019017385
	mass 74 1.3043635 1.3043635 1.3043635 0.031201867 0.03848657 0.016364204
	mass 75 1.3043635 1.3043635 1.3043635 0.031201867 0.03848657 0.016364204
	mass 76 1.5556344 1.5556344 1.5556344 0.030242637 0.034474224 0.019017385
	mass 77 0.88704824 0.88704824 0.88704824 0.017670842 0.024955548 0.015964272
	mass 78 1.5556344 1.5556344 1.5556344 0.02718952 0.037527338 0.019017385
	mass 79 1.5556344 1.5556344 1.5556344 0.02718952 0.037527338 0.019017385
	mass 80 0.88704824 0.88704824 0.88704824 0.017670842 0.024955548 0.015964272
	mass 81 0.65218174 0.65218174 0.65218174 0.015600935 0.019243287 0.008182102
	mass 82 1.0908036 1.0908036 1.0908036 0.023693038 0.028961932 0.009808643
	mass 83 1.0908036 1.0908036 1.0908036 0.023693038 0.028961932 0.009808643
	mass 84 0.65218174 0.65218174 0.65218174 0.015600935 0.019243287 0.008182102
	mass 85 1.0908036 1.0908036 1.0908036 0.02531958 0.02733539 0.009808643
	mass 86 1.069497 1.069497 1.069497 0.02913196 0.032774314 0.008582034
	mass 87 1.069497 1.069497 1.069497 0.02913196 0.032774314 0.008582034
	mass 88 1.0908036 1.0908036 1.0908036 0.02531958 0.02733539 0.009808643
	mass 89 1.0908036 1.0908036 1.0908036 0.02531958 0.02733539 0.009808643
	mass 90 1.069497 1.069497 1.069497 0.02913196 0.032774314 0.008582034
	mass 91 1.069497 1.069497 1.069497 0.02913196 0.032774314 0.008582034
	mass 92 1.0908036 1.0908036 1.0908036 0.02531958 0.02733539 0.009808643
	mass 93 0.65218174 0.65218174 0.65218174 0.015600935 0.019243287 0.008182102
	mass 94 1.0908036 1.0908036 1.0908036 0.023693038 0.028961932 0.009808643
	mass 95 1.0908036 1.0908036 1.0908036 0.023693038 0.028961932 0.009808643
	mass 96 0.65218174 0.65218174 0.65218174 0.015600935 0.019243287 0.008182102
	mass 97 250.0 250.0 250.0 12000.0 12000.0 24000.0
	mass 98 250.0 250.0 250.0 12000.0 12000.0 24000.0
	mass 99 250.0 250.0 250.0 12000.0 12000.0 24000.0
	mass 100 250.0 250.0 250.0 12000.0 12000.0 24000.0
	mass 101 200.0 200.0 200.0 9600.0 9600.0 19200.0
}

# Dampings ======================================

# Regions ======================================
eval "region 1 -ele 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95 96 97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112 113 114 115 116 117 118 119 120 121 122 123 124 125 126 127 128 129 130 131 132 133 134 135 136 137 138 139 140 141 142 143 144 145 146 147 148 149 150 151 152 153 154 155 156 157 158 159 160 161 162 163 164 165 166 167 168 169 170 171 172 173 174 175 176 177 178 179 180 181 182 183 184 185 186 187 188 189 190 191 192 193 194 195 196 197 198 199 200 201 202 203 204 205 206 207 208 209 210 211 212 213 214 215 216 217 218 219 220 221 222 223 224 225 226 227 228 229 230 231 232 233 234 235 236 237 238 239 240 241 242 243 244 245" 

# mpConstraints ======================================
if {$pid == 0} {
	# Constraints
	rigidDiaphragm 3 97 2
	rigidDiaphragm 3 97 4
	rigidDiaphragm 3 97 6
	rigidDiaphragm 3 97 8
	rigidDiaphragm 3 97 10
	rigidDiaphragm 3 97 12
	rigidDiaphragm 3 97 14
	rigidDiaphragm 3 97 16
	rigidDiaphragm 3 97 18
	rigidDiaphragm 3 97 20
	rigidDiaphragm 3 97 22
	rigidDiaphragm 3 97 24
	rigidDiaphragm 3 97 26
	rigidDiaphragm 3 97 28
	rigidDiaphragm 3 97 30
	rigidDiaphragm 3 97 32
	rigidDiaphragm 3 98 33
	rigidDiaphragm 3 98 34
	rigidDiaphragm 3 98 35
	rigidDiaphragm 3 98 36
	rigidDiaphragm 3 98 37
	rigidDiaphragm 3 98 38
	rigidDiaphragm 3 98 39
	rigidDiaphragm 3 98 40
	rigidDiaphragm 3 98 41
	rigidDiaphragm 3 98 42
	rigidDiaphragm 3 98 43
	rigidDiaphragm 3 98 44
	rigidDiaphragm 3 98 45
	rigidDiaphragm 3 98 46
	rigidDiaphragm 3 98 47
	rigidDiaphragm 3 98 48
	rigidDiaphragm 3 99 49
	rigidDiaphragm 3 99 50
	rigidDiaphragm 3 99 51
	rigidDiaphragm 3 99 52
	rigidDiaphragm 3 99 53
	rigidDiaphragm 3 99 54
	rigidDiaphragm 3 99 55
	rigidDiaphragm 3 99 56
	rigidDiaphragm 3 99 57
	rigidDiaphragm 3 99 58
	rigidDiaphragm 3 99 59
	rigidDiaphragm 3 99 60
	rigidDiaphragm 3 99 61
	rigidDiaphragm 3 99 62
	rigidDiaphragm 3 99 63
	rigidDiaphragm 3 99 64
	rigidDiaphragm 3 100 65
	rigidDiaphragm 3 100 66
	rigidDiaphragm 3 100 67
	rigidDiaphragm 3 100 68
	rigidDiaphragm 3 100 69
	rigidDiaphragm 3 100 70
	rigidDiaphragm 3 100 71
	rigidDiaphragm 3 100 72
	rigidDiaphragm 3 100 73
	rigidDiaphragm 3 100 74
	rigidDiaphragm 3 100 75
	rigidDiaphragm 3 100 76
	rigidDiaphragm 3 100 77
	rigidDiaphragm 3 100 78
	rigidDiaphragm 3 100 79
	rigidDiaphragm 3 100 80
	rigidDiaphragm 3 101 81
	rigidDiaphragm 3 101 82
	rigidDiaphragm 3 101 83
	rigidDiaphragm 3 101 84
	rigidDiaphragm 3 101 85
	rigidDiaphragm 3 101 86
	rigidDiaphragm 3 101 87
	rigidDiaphragm 3 101 88
	rigidDiaphragm 3 101 89
	rigidDiaphragm 3 101 90
	rigidDiaphragm 3 101 91
	rigidDiaphragm 3 101 92
	rigidDiaphragm 3 101 93
	rigidDiaphragm 3 101 94
	rigidDiaphragm 3 101 95
	rigidDiaphragm 3 101 96
}

# spConstraints ======================================
fix 1 1 1 1 1 1 1;
fix 3 1 1 1 1 1 1;
fix 5 1 1 1 1 1 1;
fix 7 1 1 1 1 1 1;
fix 9 1 1 1 1 1 1;
fix 11 1 1 1 1 1 1;
fix 13 1 1 1 1 1 1;
fix 15 1 1 1 1 1 1;
fix 17 1 1 1 1 1 1;
fix 19 1 1 1 1 1 1;
fix 21 1 1 1 1 1 1;
fix 23 1 1 1 1 1 1;
fix 25 1 1 1 1 1 1;
fix 27 1 1 1 1 1 1;
fix 29 1 1 1 1 1 1;
fix 31 1 1 1 1 1 1;
fix 97 0 0 1 1 1 0;
fix 98 0 0 1 1 1 0;
fix 99 0 0 1 1 1 0;
fix 100 0 0 1 1 1 0;
fix 101 0 0 1 1 1 0;

# Time Series ======================================
timeSeries Constant 1 -factor 1.0
timeSeries Path 2 -values {0.0 0.0079727832 0.0078616359 0.007746270300000001 0.0076267845 0.0075033747 0.0073763352 0.007243017300000001 0.0071032248 0.0069599007000000004 0.0068162823 0.0066758031 0.006531498000000001 0.0063811107 0.0062348436 0.0061031934 0.005996558700000001 0.0059038542 0.005812817400000001 0.005734337400000001 0.0056790090000000005 0.0056575251000000005 0.005669689500000001 0.0057035340000000006 0.005753565 0.0058142889 0.0058800159000000005 0.0059683059 0.0060924024 0.006236511300000001 0.0063847404 0.0065214918 0.0066555945000000005 0.0067992129000000005 0.006936651 0.007052310900000001 0.0071304966 0.007181410500000001 0.0072272232 0.0072643049999999995 0.0072895167 0.007299130500000001 0.007281178200000001 0.007233207300000001 0.0071695403999999996 0.0071041077 0.007051231800000001 0.0070074792 0.006961568400000001 0.006920170200000001 0.006889857300000001 0.0068773986 0.0069033951 0.006978834000000001 0.0070906680000000005 0.0072261441 0.007372313100000001 0.0075549753 0.007803953100000001 0.0080974683 0.0084136446 0.0087308019 0.0090621837 0.0094291758 0.009808136100000002 0.010175324400000001 0.0105070986 0.010827591300000002 0.011163191400000001 0.011471814 0.011711178000000001 0.0118389042 0.011883049200000002 0.011919346200000002 0.011946814200000001 0.011964472200000001 0.011971241100000002 0.011906789400000001 0.011718045000000002 0.011447190900000001 0.0111364101 0.0108280818 0.0105093549 0.0101362806 0.009732697200000001 0.009322639200000002 0.0089302392 0.008549513100000001 0.008159271300000001 0.0077766813 0.007419695400000001 0.0071058735 0.0068256999 0.006556023000000001 0.0063103806 0.0061027029 0.005946723900000001 0.0058277286 0.005716777500000001 0.005623680600000001 0.005558542200000001 0.005531270400000001 0.005531466600000001 0.0055326438 0.005534507700000001 0.0055369602000000006 0.005539903200000001 0.0055463778 0.005559032700000001 0.0055734534 0.0055857159000000005 0.0055915038000000005 0.0055885608000000005 0.005579928 0.005569038900000001 0.005559523200000001 0.0055546182 0.005554225800000001 0.0055539314999999995 0.0055537353 0.0055536372 0.0055535391 0.005563251 0.0055941525 0.0056398671 0.0056938221 0.005749542900000001 0.0058106592 0.0058870791 0.0059726223 0.0060609123 0.0061457688000000005 0.0062286633 0.0063161685 0.0064023003 0.006480976500000001 0.0065460168 0.0065990889 0.006649316100000001 0.0066936573 0.0067289733 0.006752223 0.006764289300000001 0.006772039200000001 0.0067780233 0.0067847922000000005 0.006795092700000001 0.006812358300000001 0.0068387472 0.006874063200000001 0.006917619600000001 0.006969024000000001 0.0070399503 0.007146290700000001 0.0072800991 0.0074326446 0.007595490600000001 0.007776190800000001 0.0079927956 0.008233533 0.0084862386 0.008738649900000001 0.0089953776 0.0092720196 0.0095524875 0.0098202024 0.0100586835 0.010281076200000001 0.0105162219 0.010731845700000001 0.0108942012 0.0109698363 0.0109698363 0.010963263600000002 0.0109519821 0.010936482300000001 0.010916764200000002 0.0108510372 0.010678479300000002 0.010431757800000002 0.0101456001 0.0098544393 0.009557098200000001 0.009209922300000001 0.0088294905 0.008434147500000001 0.0080421399 0.0076533696 0.0072472356000000005 0.0068374719 0.0064384011 0.006064542 0.005713736400000001 0.0053668548 0.0050363559 0.0047355813000000005 0.0044779707 0.0042549894 0.004037992200000001 0.003843558 0.0036892467 0.0035930106 0.0035473941 0.0035094294000000002 0.0034794108000000003 0.0034591041 0.003450177 0.0034663635000000003 0.0035264988000000006 0.0036173394 0.0037245627 0.0038342385 0.0039460725 0.0040794885 0.004227325200000001 0.0043818327 0.004535163 0.0046877085 0.0048491811 0.0050123214 0.0051689871 0.0053112321 0.0054457272 0.005590326600000001 0.0057248217 0.0058280229 0.0058786425 0.005879721599999999 0.005875993800000001 0.0058694211 0.0058601997 0.0058484277000000005 0.005805656100000001 0.005679891900000001 0.005493992400000001 0.0052735617 0.0050443020000000005 0.0048047418 0.0045141696 0.004188870000000001 0.0038478744000000004 0.0035101161000000002 0.0031739274 0.002812527 0.0024480855 0.0021049317000000002 0.0018072963 0.001548018 0.0012809898000000002 0.0010376037 0.0008526852 0.0007612560000000001 0.0007657686 0.0008021637000000001 0.0008623971000000001 0.0009416619 0.0010352493000000001 0.0011744532 0.0014270607 0.0017590311 0.0021315168000000002 0.0025058664000000004 0.0028756053000000004 0.0032896854000000002 0.0037254456 0.0041563989 0.004556156400000001 0.0049259934 0.005307406200000001 0.005670572400000001 0.0059820399000000005 0.0062082585 0.006350111100000001 0.006476169600000001 0.006581627100000001 0.0066571641 0.006693559200000001 0.006669230400000001 0.006559652700000001 0.0063883701000000005 0.0061807905 0.0059626161 0.0057331602 0.0054459234 0.005119348500000001 0.0047761947 0.0044387307 0.004113333 0.0037734165 0.0034312437000000003 0.0031016277000000003 0.0027991853999999997 0.0025251921000000004 0.0022561038 0.0020029077 0.0017793378 0.0015985395000000001 0.0014573736 0.0013217013 0.0012024117 0.0011135331000000001 0.0010687995 0.00106929 0.0010838088 0.0011082357 0.0011401182 0.0011774943000000002 0.0012286044 0.0013172868 0.0014326524 0.0015618500999999999 0.0016917345 0.0018186759000000002 0.0019588608 0.0021059127 0.0022515912000000003 0.0023875578 0.0025144992 0.0026483076000000006 0.0027766224 0.0028849248000000004 0.0029588922000000004 0.0029962683 0.0030271698 0.0030522834000000004 0.0030699414 0.0030785742 0.003065625 0.0030027429000000004 0.0029019942000000003 0.0027785844 0.0026472285000000003 0.0025101828 0.0023389002 0.002141523 0.0019289403 0.0017122374 0.0014948478000000002 0.0012616641 0.0010188666 0.0007744014 0.0005364108 0.0003072492 7.583130000000001e-05 -0.00015225120000000002 -0.0003696408 -0.0005691762 -0.0007508574 -0.0009301842000000001 -0.0010989162 -0.0012464586 -0.0013623147000000001 -0.0014462882999999999 -0.0015242778 -0.001592163 -0.0016426845000000001 -0.0016688772 -0.0016638741000000001 -0.0016283619000000001 -0.0015693057 -0.0014938668 -0.0014093045999999999 -0.0013117932 -0.0011718045 -0.0009985599 -0.0008045181 -0.0006025302000000001 -0.0003961278 -0.00016451370000000002 8.426790000000001e-05 0.00033952410000000004 0.0005904639 0.0008341443000000001 0.0010880271 0.0013413213 0.0015803910000000002 0.0017916984000000001 0.001975734 0.0021665385 0.0023442957 0.0024835977 0.0025594290000000002 0.0025653150000000003 0.0025597233 0.0025494228 0.002534904 0.0025164612 0.0024777117 0.0023639157 0.0021927312 0.0019891737 0.0017778663 0.0015701886000000001 0.0013314132000000001 0.0010689957 0.0007953948000000001 0.0005232654 0.0002577087 -1.87371e-05 -0.0002981259 -0.0005687838 -0.0008195274 -0.001047708 -0.0012760848 -0.0014932782 -0.0016838865 -0.0018324099 -0.0019352187 -0.0020285118 -0.0021094443000000004 -0.0021700701 -0.0022024431 -0.0021992058000000004 -0.0021627126 -0.0021024792 -0.0020279232 -0.0019487565000000002 -0.0018660582000000002 -0.00175599 -0.0016311087 -0.0015083856 -0.0014047920000000002 -0.0013285683000000001 -0.0012547971 -0.0011875986 -0.0011354094000000001 -0.0011066661 -0.0011112768 -0.0011571876 -0.0012355695000000001 -0.0013362201 -0.0014487408 -0.0015737202000000003 -0.0017487306 -0.0019635696000000003 -0.0022021488 -0.0024479874000000006 -0.002692845 -0.0029598732 -0.0032425974 -0.0035297361000000004 -0.0038101059 -0.0040777227000000004 -0.0043473996 -0.0046141335 -0.004869487800000001 -0.0051052221 -0.0053178048 -0.0055227357 -0.0057158946 -0.0058904145 -0.0060392322 -0.0061613667 -0.0062777133 -0.006383170800000001 -0.0064686159 -0.006525023400000001 -0.006549450300000001 -0.006567108300000001 -0.0065812347 -0.006591142800000001 -0.0065963421 -0.006593104800000001 -0.006568383600000001 -0.0065268873 -0.0064756791 -0.006421920300000001 -0.0063698292000000005 -0.0063098901 -0.0062428878 -0.0061712748 -0.006097699800000001 -0.0060236343000000005 -0.0059463315 -0.0058658895 -0.005782896900000001 -0.005698138500000001 -0.005611712400000001 -0.0055214604 -0.005428854 -0.0053355609 -0.0052437392999999995 -0.0051530949 -0.0050568588 -0.0049605246 -0.0048712536 -0.004796599500000001 -0.0047397996000000005 -0.0046858446 -0.004636794600000001 -0.0045985356 -0.0045768555 -0.0045787194 -0.0046132506 -0.004674465 -0.0047547108 -0.0048460419000000005 -0.004948458300000001 -0.005096393100000001 -0.005283371700000001 -0.005495463900000001 -0.0057184452 -0.0059444676 -0.0061966827 -0.0064698912 -0.0067530078 -0.0070348491 -0.007307861400000001 -0.0075858768 -0.007865461800000001 -0.0081399456 -0.0084023631 -0.0086477112 -0.008882464500000001 -0.0091082907 -0.009325189800000001 -0.0095330637 -0.009731421900000002 -0.009918891 -0.010098414 -0.0102735225 -0.010447846200000001 -0.0106245243 -0.0108024777 -0.010979450100000001 -0.0111535776 -0.0113230944 -0.0114895701 -0.0116691912 -0.0118486161 -0.0120090096 -0.012131732700000002 -0.012205503900000001 -0.012266325900000001 -0.012318417 -0.0123575589 -0.0123796314 -0.012371391 -0.012277901700000001 -0.012111033600000001 -0.0118958022 -0.011657223000000001 -0.011407754700000002 -0.011083239900000002 -0.010692900000000002 -0.0102635163 -0.0098219682 -0.0093854232 -0.0089128755 -0.0084158028 -0.0079195149 -0.007448831100000001 -0.007019545500000001 -0.0065888865 -0.0061701957 -0.0057906468 -0.0054777078 -0.0052467804 -0.0050340996 -0.0048424122 -0.0046923192 -0.0046045197 -0.0045941211 -0.0046282599 -0.004691142000000001 -0.004774625100000001 -0.004870665 -0.004977594 -0.005134946400000001 -0.005336051400000001 -0.0055627605000000005 -0.0057967290000000005 -0.006023830500000001 -0.0062624097 -0.006513643800000001 -0.0067723335 -0.007033377600000001 -0.007292459700000001 -0.0075552696 -0.0078213168 -0.0080887374 -0.0083554713 -0.0086201451 -0.008888154300000001 -0.0091567521 -0.0094212297 -0.0096768783 -0.0099214416 -0.0101681631 -0.0104107644 -0.0106375716 -0.0108369108 -0.0110027979 -0.011168292600000001 -0.011324762100000002 -0.0114517035 -0.011528810100000002 -0.0115408764 -0.011522041200000001 -0.011485548000000002 -0.0114344379 -0.0113720463 -0.011294253 -0.011142786600000001 -0.010924416000000001 -0.0106636662 -0.0103854546 -0.0101077335 -0.0097916553 -0.0094407516 -0.0090736614 -0.0087088275 -0.0083592972 -0.007991814600000001 -0.0076183479 -0.0072647955 -0.0069570558000000005 -0.0067129830000000005 -0.0064771506 -0.0062559351 -0.0060769026 -0.005967423 -0.0059518251000000005 -0.006010587 -0.0061241868 -0.0062790867 -0.0064619451 -0.0066706038 -0.007000710300000001 -0.0074439261 -0.007958656800000002 -0.0085034061 -0.009046487700000001 -0.0096536286 -0.0103166865 -0.010999070100000001 -0.0116641881 -0.0122851611 -0.0129277161 -0.0135713502 -0.01416564 -0.0146599659 -0.0150163632 -0.0153345015 -0.0156232098 -0.0158520771 -0.0159909867 -0.016010606700000003 -0.0159103485 -0.0157200345 -0.015471056700000001 -0.0151944147 -0.014910120900000002 -0.014526844200000001 -0.0140653818 -0.013586850000000001 -0.0131525613 -0.012812252400000002 -0.0124803801 -0.0121598874 -0.0118943307 -0.0117273645 -0.0117006813 -0.011814771600000001 -0.0120395187 -0.012346277400000001 -0.0127061082 -0.0131058657 -0.013704471900000001 -0.014497218000000001 -0.015415237800000002 -0.0163896651 -0.0173639943 -0.0184387779 -0.019611171000000004 -0.020828592 -0.022038263100000004 -0.0231972165 -0.024383736000000003 -0.025582321800000002 -0.026735193 -0.0277845687 -0.028689246900000003 -0.0296044218 -0.030494581200000002 -0.031245929100000003 -0.0317443752 -0.031898490300000006 -0.0319465593 -0.0319841316 -0.0320105205 -0.032025235500000006 -0.0320076756 -0.0316956195 -0.0310973076 -0.0303287922 -0.0295060275 -0.0287296641 -0.0278634411 -0.026895586500000002 -0.025890944400000004 -0.0249140646 -0.024019785000000002 -0.023117166900000003 -0.0222164127 -0.0213814836 -0.020676340799999998 -0.0201534678 -0.019685628900000002 -0.0192552642 -0.018908382600000002 -0.0186914835 -0.0186455727 -0.0187146351 -0.0188540352 -0.0190433682 -0.0192620331 -0.019496099700000002 -0.0198294435 -0.0202570614 -0.020731178700000002 -0.0212039226 -0.021633698700000002 -0.0220809366 -0.022541516100000002 -0.0229718808 -0.0233285724 -0.0235739205 -0.0237789495 -0.023963868000000003 -0.0241111161 -0.0242029377 -0.024217947 -0.0240859044 -0.0238178952 -0.023456691 -0.023044867200000003 -0.022615777800000004 -0.022035712500000002 -0.021310949699999998 -0.0205235991 -0.0197559666 -0.0190785861 -0.018344405700000004 -0.0175802067 -0.016911753300000002 -0.016465005900000003 -0.016357194000000002 -0.016487961300000003 -0.0167651919 -0.0171562185 -0.0176286681 -0.0181752813 -0.0192419226 -0.0207537417 -0.022380239700000002 -0.0237910158 -0.0246804885 -0.025355808900000002 -0.025968345300000004 -0.026459041500000002 -0.026768645100000002 -0.026783458200000002 -0.025278604200000002 -0.022117331700000003 -0.0177628689 -0.0126785421 -0.007243409700000001 0.00010575180000000001 0.0096339105 0.0206958627 0.032646699 0.044913123000000006 0.058670863200000006 0.07399702620000001 0.0901518399 0.1063955322 0.12205562760000001 0.1381509927 0.15463493190000002 0.17065368090000002 0.1853532792 0.19797531570000002 0.2102254551 0.2221323426 0.23248974060000002 0.2400913134 0.24384010680000004 0.24596200980000002 0.2477166264 0.24902626140000003 0.2498127291 0.2499366294 0.2477164302 0.24315115050000002 0.2372226732 0.2309130774 0.2251534302 0.219178944 0.21268315440000002 0.2060632683 0.1997162964 0.1940297337 0.1889462898 0.1841960916 0.17960148000000004 0.174984894 0.1701873135 0.16562016990000003 0.1612052775 0.1565183538 0.15113492010000001 0.1446248079 0.13647132450000002 0.1266028569 0.11511191340000002 0.1020912966 0.08757975600000001 0.0698096277 0.0485259498 0.024603185700000002 -0.0010842012000000002 -0.0277417971 -0.057500432100000005 -0.09042926670000001 -0.1248505947 -0.15908670989999998 -0.19158763230000003 -0.22566924000000002 -0.2609956386 -0.2941957197 -0.32189837490000006 -0.3409032879 -0.35590052159999996 -0.3694810932 -0.3804128667 -0.3874635099 -0.38929542930000005 -0.38074954590000004 -0.3618287046 -0.3357496044 -0.30572855190000003 -0.2747798658 -0.2362108698 -0.1880907597 -0.1341152568 -0.0779804748 -0.023246757000000003 0.033688226700000004 0.0938632572 0.1543839921 0.2123558928 0.2649981186 0.31578144750000003 0.3656166399 0.4117959396 0.4516117866 0.4824941571 0.5098808322 0.5357344005 0.5572123164 0.5714721324 0.5757723459 0.5743501902000001 0.5709613257 0.5659436088 0.5596353864 0.5522856363 0.5386537584000001 0.5172149844 0.49034902410000003 0.460435293 0.4297874796 0.39571950780000004 0.35657407620000003 0.313505037 0.2676661443 0.22016887110000002 0.1689596901 0.11346687450000001 0.0552355974 -0.004188870000000001 -0.0633075597 -0.12429897840000001 -0.1874679228 -0.2505490677 -0.311277186 -0.36744679350000004 -0.42211841400000005 -0.47609421120000006 -0.5265671517 -0.5707298097 -0.6058604007 -0.6374622366 -0.6677427636000001 -0.6932251215 -0.7104323520000001 -0.715969116 -0.7158678768000001 -0.7156062441 -0.7151938317000001 -0.7146399591 -0.7139153925 -0.7090876953 -0.6998265648 -0.6893979462 -0.6810677847000001 -0.6780724974 -0.6791317812000001 -0.6817890159 -0.685793556 -0.6908945598 -0.6968807199000001 -0.7087120704000001 -0.7281859995000001 -0.7527502395 -0.7798526208000001 -0.8069731506000001 -0.8367901551000001 -0.8708407632 -0.9069900246 -0.943102989 -0.9770790411 -1.0125160965000002 -1.0499576292000001 -1.085100777 -1.1136426777000001 -1.1313206901 -1.1426612463 -1.1525848461000001 -1.1604212703 -1.1655003978 -1.1671016841000001 -1.1540586024000001 -1.1219910858000002 -1.0763190612 -1.0224622593000001 -0.9657790002 -0.8954594487 -0.8047104741000001 -0.6995708181 -0.5860790262000001 -0.47022822360000005 -0.34423652970000007 -0.2042026056 -0.0576334557 0.08796401370000001 0.22513390830000002 0.3641185548 0.5081457375 0.6445409364 0.7606294352999999 0.8437940046000001 0.9077823783000001 0.9667498959 1.0152590706 1.0478724156 1.0591342956 1.0367896662 0.9806386977000001 0.9010152441 0.8082534537 0.7126470576 0.5979156741 0.45321944940000003 0.2912105367 0.1245413835 -0.0341588124 -0.1928480211 -0.35874542160000006 -0.5219457588 -0.6725434833 -0.8006519790000001 -0.9180206829 -1.0331915544 -1.1350825308 -1.2126112551000001 -1.2547093986000002 -1.2750529842 -1.2920841252000002 -1.30509297 -1.313369667 -1.3162001463000002 -1.3032284814000001 -1.2707254989 -1.2266542701000003 -1.1789780625000001 -1.1356578873 -1.0939865769000001 -1.0488097611 -1.0035644715 -0.9616876416 -0.9266156163000001 -0.8961373197 -0.8671081563 -0.8412525279 -0.8202947382 -0.8059588947000002 -0.7957629693 -0.7866193626000001 -0.7792251732000001 -0.7742775978 -0.7724734407 -0.7726192173 -0.7729668837 -0.7733820429 -0.773730396 -0.7738774479000001 -0.7736371029 -0.7729557984000001 -0.7719007329 -0.7705393011 -0.7689386034000001 -0.7661071431 -0.7612588449000001 -0.7548374151 -0.7472865599999999 -0.7390501821000001 -0.7293091464 -0.7170601842000001 -0.7025837634000001 -0.6861609405 -0.6680725758 -0.6471913041 -0.622379754 -0.5940800622 -0.5627350521 -0.528787449 -0.4907559429 -0.4472293653 -0.39906226530000005 -0.3471105654 -0.29222999190000004 -0.232944336 -0.16774658550000002 -0.09789261660000001 -0.0246404637 0.050751838800000004 0.1294416747 0.21280303260000002 0.2993684346 0.38766677310000003 0.4762273329 0.5658748407 0.6578260308 0.7506228429 0.8428029984000001 0.9329044149000001 1.0216145772 1.1101427640000001 1.1972072007 1.2815211096 1.3617979092 1.4387990517 1.5138707634 1.5859649438999999 1.6540279011 1.7170059429 1.7759263725 1.8323348535000001 1.8852283134 1.9335965184000001 1.9764293328 2.015519436 2.0528874918000004 2.0867385645 2.1152661426 2.1366636165 2.1532301559 2.1686706054 2.1815887077 2.1905686836 2.1941948520000003 2.1912275232 2.1822451929 2.1686723712 2.1519348435000003 2.1334585914 2.1094463601 2.0752054380000002 2.0334746790000002 1.9870285473000002 1.9386413109 1.8864525033000001 1.8267728778000003 1.7620465959 1.694753037 1.6273710900000002 1.5588284238 1.4867070696 1.4134642362 1.3415876415 1.2735649053000002 1.2085913133000001 1.1442027897 1.0823212116 1.0249002405 0.9738932436000001 0.9285257214000001 0.8860587219000001 0.8471138067 0.8123403978 0.7823881134 0.7569731502 0.7345564173000001 0.7144009875000001 0.6957788607000001 0.6779624292 0.6610403754 0.6455297844 0.6307713261 0.6160939965000001 0.6008272821 0.5845329702000001 0.5676012045000001 0.5505544656 0.5339140569 0.5182010856 0.5024798739 0.4858380918 0.4701302217 0.4572386064 0.4490450982 0.4447490049 0.4410479862 0.4381012584 0.4361138505 0.4352905953 0.4379722569000001 0.4465044063 0.45899273250000006 0.4734936783 0.48806378460000005 0.5032620252000001 0.5214694833 0.5412615507 0.5611587813000001 0.5796821214000001 0.5972968593000001 0.6156555876 0.6331994973 0.6483221028 0.6594167222999999 0.6671390562 0.6742548378 0.6802139223000001 0.6844094631000001 0.6862349079 0.6845638725000001 0.6788732877 0.6702273423 0.6597112185 0.6484099023 0.6353883045000001 0.6182082477 0.5978669184000001 0.5754242871 0.5519403243000001 0.5272107858 0.49973493780000006 0.4699582524 0.4383663246 0.40544504370000006 0.37102862070000003 0.3343262715 0.2956143438 0.2551919445 0.2133580824 0.16995501270000002 0.12443033430000001 0.07703822430000001 0.0280503216 -0.0222613425 -0.0740071305 -0.1276429131 -0.1829425698 -0.2396637936 -0.2975645718 -0.3567139668 -0.4174813251 -0.47967809850000004 -0.543102201 -0.6075511542 -0.6731195265000001 -0.7401368358000001 -0.8083423323 -0.8774611398000001 -0.9472180878 -1.0177633674 -1.0895303844 -1.1620398222000001 -1.2347888202000001 -1.3072748121 -1.3796818335 -1.4527133595 -1.525609017 -1.5975688005000002 -1.6677928026000002 -1.7365621779000002 -1.8050577561 -1.8721558998000003 -1.9366670484000001 -1.9974016413 -2.055060603 -2.1118784553000003 -2.1659096790000003 -2.2150849527000003 -2.2573348569 -2.2948144524000003 -2.3328756828 -2.3670648081000003 -2.3926289814 -2.4048148653 -2.4047149014 -2.4026649057 -2.3991858873000003 -2.3944214646 -2.3885154522 -2.3755184775 -2.3450497947 -2.3018440041000003 -2.2511316996 -2.1981436713 -2.1425652144000003 -2.0762682534000003 -2.0019459276 -1.9227155607000002 -1.8416942802 -1.7587615212 -1.6696146177000002 -1.5768176094 -1.4832048996 -1.3916109897000002 -1.3020447087000002 -1.2109018626 -1.1207938734 -1.0345844763 -0.9551377989000001 -0.8819737398 -0.8103178701 -0.7429646664 -0.6830264493000001 -0.6336157356 -0.592889913 -0.5529240711000001 -0.517623669 -0.49140065610000006 -0.4786670799 -0.4781887443 -0.47853699930000004 -0.47914924140000004 -0.4800130119 -0.4811158521000001 -0.4855209345 -0.49888784430000005 -0.5179666266 -0.5391277776 -0.5587417935000001 -0.5757890229 -0.5940960525000001 -0.6122246382000001 -0.6284517516 -0.64105407 -0.6500183499000001 -0.6584178681 -0.6656659866000001 -0.6709755510000001 -0.6735593088 -0.6728609349 -0.6694438176 -0.6640420392 -0.6573777138 -0.650172465 -0.6422072355 -0.631736532 -0.619341597 -0.6057324783 -0.5916193218 -0.5773516578 -0.5622279732 -0.5460060591 -0.5284842219 -0.5094605718 -0.48874832640000004 -0.4661332353 -0.4413107961 -0.4139725824 -0.38381026590000006 -0.35001638549999997 -0.31127041710000003 -0.267914043 -0.22037792220000002 -0.16909300800000002 -0.113244678 -0.05021013060000001 0.018908775 0.09278994510000001 0.17011118790000002 0.2511185382 0.3387555846 0.43156475730000005 0.5278076262 0.6257459574 0.7250731884 0.8282915559 0.9341125164 1.0409875614000001 1.1473681824000002 1.2528113598 1.3592245500000002 1.4656757049 1.5710263740000001 1.6741381068 1.7748253962 1.8747911601 1.9730533194000002 2.0684372247000002 2.1597679323000003 2.2472339904000003 2.3334055209 2.4165331065 2.4945647895 2.565448416 2.6299573083000003 2.693761254 2.7532447776000004 2.8041289533000002 2.8421344629 2.8672234398 2.8896947163 2.9087449515000006 2.9226318894000003 2.9296136664 2.9268025128 2.9112223689000003 2.8860199883999997 2.8547160822 2.8208309688 2.7842247576 2.7364548645 2.6801180946 2.6187403581 2.5558473690000003 2.492869131 2.4254462763 2.3545961019 2.2818538728 2.2087547559000003 2.136188322 2.0628226674000003 1.9885495878000001 1.9134106776 1.8374472369 1.7608506588000001 1.6838980758 1.6060698522 1.5267906315000002 1.4454849591 1.3617257076000002 1.27576107 1.1877181839 1.0976933835 1.0057828068 0.9116029809 0.8140940334000001 0.7144130538 0.6138953792999999 0.5138766414 0.4145249835 0.31334719410000006 0.2121876513 0.1132969653 0.0189257463 -0.07039656000000001 -0.1586323107 -0.2438052813 -0.3233381886 -0.39465384750000004 -0.4573348425 -0.5170280058000001 -0.5721627564 -0.6203964663 -0.6593864094 -0.6889644423 -0.7155935891999999 -0.7388248464 -0.7574190147000001 -0.770136993 -0.7767959229 -0.7811692209 -0.7844425236000001 -0.7874382033 -0.7909789266 -0.7955031024000001 -0.8001573588 -0.8052615999000001 -0.8112834684000001 -0.8186906070000001 -0.8287078923000001 -0.8440403337000001 -0.8636202108000001 -0.8860078080000001 -0.9097630173 -0.9346402944 -0.9638747811 -0.9960234264000001 -1.0290979395 -1.0611099315 -1.0916020602 -1.1244258297 -1.1569999347000002 -1.1859973137000002 -1.2080908071 -1.2220096275 -1.2341965905 -1.2446351172 -1.2523820742000003 -1.2564945242999999 -1.2545963874000001 -1.2412429173 -1.2187582992000001 -1.1903058657 -1.1590488513 -1.1255488785 -1.0814757858 -1.0286467776000001 -0.9702437274 -0.9094487049 -0.8477101565999999 -0.7800516657000001 -0.7078808691 -0.6335267589 -0.5593184253 -0.4864634793 -0.411903261 -0.3367513035 -0.26274083760000005 -0.1916051922 -0.12423815640000001 -0.058199590800000006 0.005869224900000001 0.06684916590000001 0.123620715 0.1757805831 0.22568964480000003 0.27284003640000004 0.3162874473 0.355087665 0.38946484800000003 0.4234154922 0.4550066352 0.4814946162 0.5001358725 0.5099300784 0.5176828233 0.5240740383 0.5286956274 0.5311394946000001 0.5289543171000001 0.513064962 0.48557675340000006 0.45015980850000004 0.4104842445 0.36720644850000006 0.30857590440000005 0.2361932118 0.1538500338 0.0653382297 -0.0280626822 -0.1355411403 -0.2548020951 -0.38163754710000003 -0.511839693 -0.6434246565 -0.7837899624000001 -0.9298431063 -1.0767183282000001 -1.2195500643 -1.3558921911000001 -1.4937762537000001 -1.6296723198 -1.7580445083 -1.8733571343000002 -1.9736530047 -2.0723604399 -2.1647987946000002 -2.2431507741 -2.2995985932 -2.3306494014 -2.3553912024 -2.3760087813000004 -2.3911032321 -2.3992756488 -2.3972556717 -2.3756545422 -2.3384245131 -2.291540463 -2.2409772705 -2.1900786741 -2.1283979067 -2.0569761036 -1.9792797264 -1.8987754329000002 -1.817759646 -1.7318985038999999 -1.6414983729000001 -1.5479494281000001 -1.4526417465 -1.3564329183000001 -1.2573235674 -1.1558175354 -1.0529581158 -0.9497887002000001 -0.846809991 -0.7419285342 -0.6362527617000001 -0.5315085468 -0.42942166470000004 -0.3308284179 -0.23216081130000002 -0.1351205856 -0.04245748380000001 0.0430788492 0.120275505 0.19587558330000002 0.2676058128 0.33132676590000004 0.38289881880000004 0.4203860661 0.45464111460000006 0.48515090130000005 0.5087553309 0.5222945043 0.5233663449 0.5157433863 0.5019728931 0.48387128490000003 0.4632548832 0.4404623292 0.4076881002 0.3664229238 0.320195457 0.2725343568 0.22596854310000003 0.17629452900000003 0.1238933349 0.0704327589 0.0175809915 -0.0334896723 -0.08487543330000001 -0.1361177721 -0.1860730389 -0.2335977801 -0.27802756440000004 -0.321655185 -0.36377746110000003 -0.4029611517 -0.4377726234 -0.4677916158 -0.49838773050000007 -0.52741503 -0.5510277981 -0.5653805148000001 -0.5681498778 -0.5685573852000001 -0.5688665964 -0.5690762361 -0.5691851271 -0.5676466248 -0.5537171115 -0.5287536045000001 -0.4969426194 -0.46247076989999997 -0.42827526810000005 -0.387768699 -0.3409822584 -0.2900299032 -0.23702568840000002 -0.18350448660000002 -0.1265307534 -0.06638505480000001 -0.0043630956 0.058239811800000006 0.1203660513 0.1830921723 0.2466059382 0.31070251620000006 0.37517726970000004 0.43976640780000004 0.5040572238000001 0.5685789672 0.6340294233000001 0.7011062793 0.7703687052000001 0.8411859180000001 0.9136752453 0.9882235935000001 1.0652176728 1.1451604419 1.2289998411 1.3159759878000001 1.4049903582 1.4949447228000001 1.5852393963000002 1.6788555396000002 1.7742809412 1.8687827313 1.9596284325000002 2.0450068245 2.1304709559 2.2141713474 2.2920136974000003 2.3599039986 2.415422124 2.4699474774 2.521245537 2.5628388578999997 2.588249799 2.5929443745 2.5918667460000004 2.5896605751 2.5864252371 2.5822603035000005 2.5759043064 2.5552376775 2.5215870231 2.4802332624 2.4364573146 2.3946633792000003 2.3496594156 2.3003848647000003 2.2479424686 2.1934348713 2.1377981430000004 2.0799995850000004 2.0196069687000002 1.9565958672000001 1.890942246 1.8225290718000002 1.7504823717 1.6750059975 1.5966211545 1.5158491461 1.4329529784000001 1.3459087503 1.255527945 1.1635199550000002 1.0715937804 0.9810292338000001 0.8887876677 0.7958280096 0.704575782 0.6174568017000001 0.5363370288 0.45703426410000003 0.38016810720000005 0.30829828140000004 0.24398431380000002 0.1890646965 0.1373847336 0.0891665235 0.0472527099 0.014485642200000001 -0.0070760511 -0.0248744322 -0.040448592 -0.05249537010000001 -0.0597117042 -0.06086879370000001 -0.0564057342 -0.047766852 -0.0363000411 -0.023352999300000003 -0.009912318300000002 0.0074216574 0.028674826200000003 0.0523744128 0.0770480343 0.1014279444 0.127072854 0.1541495331 0.1820026737 0.20997696780000003 0.23751991620000001 0.26545153680000005 0.2936872674 0.3216868713 0.34891011180000003 0.37492554510000003 0.40071073770000004 0.4260707649 0.45028164870000004 0.4726196073 0.49256726130000006 0.512241903 0.5311999242000001 0.5479094934000001 0.5608384848 0.5687424018 0.5748134184000001 0.5800611798 0.584094267 0.5865215553 0.5867456157000001 0.5816743362000001 0.5715873999 0.5580454797 0.5426094447 0.526503681 0.5058042867 0.48011022900000005 0.450937251 0.41980119390000004 0.3879853038 0.353037375 0.3148787313 0.27480753 0.2341218303 0.1939429152 0.1525020417 0.109973043 0.06764112720000001 0.026791600500000002 -0.0114694596 -0.0490592214 -0.08586879389999999 -0.12060453239999999 -0.1519727922 -0.17890801110000001 -0.20427745590000002 -0.22818246390000002 -0.2491218108 -0.265593978 -0.2763478962 -0.2849122224 -0.29243090070000005 -0.2982963978 -0.30190127850000004 -0.3026426202 -0.300374352 -0.2957932782 -0.2896877304 -0.2828454516 -0.27594382230000003 -0.2674937826 -0.2573530875 -0.24627288870000003 -0.23500404360000002 -0.224242866 -0.21344068260000001 -0.20240502120000003 -0.191362689 -0.1805401989 -0.1701572949 -0.160194357 -0.1504967796 -0.1409406624 -0.13140200700000002 -0.1217732958 -0.11228329800000002 -0.10288786860000002 -0.0933793299 -0.0835501023 -0.0731881917 -0.0621088758 -0.0505036458 -0.038654146800000004 -0.026842122 -0.015232477500000001 -0.0017596197000000003 0.012667554900000001 0.0257017095 0.034995997800000005 0.03841134930000001 0.0395140914 0.0403880643 0.041015413800000004 0.0413780895 0.041073390900000006 0.0307204074 0.008934065100000001 -0.0207500139 -0.0547960113 -0.0900660024 -0.1341698004 -0.18896522310000002 -0.2513552535 -0.31824267840000003 -0.3867959394 -0.4616964666 -0.5437523097 -0.6302761173000001 -0.7185805380000001 -0.806124978 -0.8950221188999999 -0.9860340996000001 -1.0780088337 -1.1697944310000001 -1.2602534220000001 -1.3491719487000002 -1.4373817029 -1.5257024082 -1.6149534939 -1.7059074975 -1.7977773627000002 -1.8904542966000002 -1.9845656487 -2.0807383761000002 -2.1796653591 -2.283455061 -2.3909135067000005 -2.4993736515 -2.606168745 -2.7089751906 -2.8161086310000005 -2.9256268824 -3.0286670022 -3.1163657535000002 -3.1804362369 -3.2347971747000006 -3.2850715608 -3.3261107148000004 -3.3527661525 -3.3596842626 -3.3366042756000005 -3.2859310149000005 -3.2158162962 -3.1344117390000004 -3.0491364501000002 -2.9381520942 -2.7965795697000004 -2.6362403190000006 -2.4689558826000004 -2.3060294406 -2.1356405316 -1.9547724825000001 -1.7724454902000002 -1.5976800459 -1.4390878581 -1.2862348146 -1.1364874209 -0.9975240621000001 -0.8770231233000001 -0.7821867141 -0.6972081777000001 -0.6171262047000001 -0.5501745243 -0.5045867676000001 -0.48816149220000005 -0.4844513502 -0.4815344448 -0.4794464844 -0.4782234717 -0.4780954512 -0.48871654200000003 -0.5115009537 -0.5409595989 -0.5716032921 -0.5980561533000001 -0.6225639858 -0.6476686587000001 -0.6725470149000001 -0.6963757992 -0.7183446075000001 -0.7386653358 -0.7579229544 -0.7763530014000001 -0.7941905244 -0.8116677261 -0.8287532145000001 -0.8453577186 -0.8614980135000001 -0.8771910705 -0.892463769 -0.9079178544000001 -0.9233775315000001 -0.9381135249000001 -0.9513967554 -0.9625306149 -0.9731873160000001 -0.9836847027 -0.9926696817000001 -0.9987892578 -1.0007164323 -0.9996075099 -0.9969141744000001 -0.9929114982 -0.9878743575000001 -0.9820292652 -0.971529426 -0.9549892755000001 -0.934074846 -0.9104521698000001 -0.8857458810000001 -0.8574394203 -0.8240459841000001 -0.7867098108000001 -0.7465751388 -0.7047590328 -0.6594851961 -0.609930864 -0.5572431198000001 -0.5025690468 -0.44703493110000003 -0.38932181820000006 -0.3289044807 -0.2669587452 -0.20466004590000003 -0.1431674343 -0.0814586103 -0.019077016500000002 0.0429348384 0.1035344457 0.1616929326 0.2183733468 0.2740962069 0.32800716 0.3792521475 0.42698956950000005 0.47238142050000004 0.5160594645 0.5572048608 0.5949984744000001 0.62863461 0.6596229285 0.6888369123 0.7154220123 0.7385233851 0.7572974688 0.7732161558 0.7875626922 0.8000289459000001 0.8103071772 0.8180906274 0.8236331793000001 0.8278526565 0.8315628966 0.8355777372 0.8407073862000001 0.8468051841 0.8536226436000001 0.8615298960000001 0.8708972688000001 0.8821025451000001 0.897520824 0.9180411858 0.9425100726000001 0.9697738284 0.9986888034000001 1.0316169513000002 1.0698711444 1.1117599425000002 1.1555917092 1.1996813808 1.2451626008999999 1.2930861186000002 1.3423527234000001 1.3918629105000002 1.4405184504000001 1.4880177837 1.5350915592 1.5823086588 1.6302380625000001 1.6794461016 1.7289717885000002 1.7786137239000002 1.8297193113 1.8836361504 1.9417114485 2.0048201595 2.0726220726 2.1446143272000002 2.2202936703000002 2.2991609691 2.3843997648000004 2.4765634395 2.5719099687 2.6666972298 2.7571894767000003 2.8492855605 2.9450227239 3.0363246882 3.1151152728 3.1733241831 3.2190219099000004 3.2617235646000005 3.2972789286 3.3215381757 3.3303502044 3.3169442508 3.2817388095 3.2309884422 3.1709473182000005 3.1078680372000003 3.0312404595 2.932144254 2.8182263157000005 2.6971332453 2.5765117416 2.4531814026000003 2.3215458195000003 2.1853273968 2.0482483428 1.9140307677000001 1.7816930829000002 1.6487467857000002 1.5166541547 1.3868771742000001 1.2608781228000001 1.1378555235 1.0166682771 0.8983351521 0.783874917 0.6743064384 0.5680544265 0.464028696 0.3641418045 0.2703066039 0.18443614230000002 0.10371308580000001 0.0257174055 -0.0465940665 -0.11026302660000001 -0.16233146550000002 -0.20824913250000002 -0.25288100280000003 -0.29132129160000003 -0.3186605844 -0.3299894667 -0.33105336120000006 -0.331886034 -0.3324890547 -0.33285742020000003 -0.33298622550000007 -0.3267291132 -0.3098636631 -0.2865366603 -0.2609013645 -0.23711093730000002 -0.2142555012 -0.18917290080000002 -0.16366229010000002 -0.1395291015 -0.1185785712 -0.09884742390000001 -0.0784146654 -0.06013628100000001 -0.0468752211 -0.0414944361 -0.041620788900000004 -0.0420503688 -0.0427594356 -0.0437344515 -0.044962271100000006 -0.05088447 -0.0651640041 -0.08507251620000002 -0.10786840560000001 -0.1308100716 -0.1546135461 -0.1820736981 -0.21246115410000002 -0.24503604390000003 -0.27905839920000003 -0.314483094 -0.3521934207 -0.39264377850000004 -0.4362866046 -0.4835743362 -0.53516493 -0.5916657231 -0.6533551233 -0.7205106555 -0.7934097465 -0.8746485147 -0.9661320621 -1.0658934837 -1.1719508652000001 -1.2823222923000002 -1.4007617577 -1.5306457653 -1.6663494573000002 -1.8022065777000003 -1.9325509686000002 -2.0637556965 -2.2022462133 -2.3355753948 -2.4511981149 -2.5365688551 -2.5987280562 -2.6566151985 -2.7051295724999997 -2.7390103695 -2.7529964865000003 -2.733365205 -2.6732439333 -2.5841754117000004 -2.4778079361000005 -2.3657897043 -2.2360514733000003 -2.0678110524 -1.8749444904 -1.6715930004 -1.4718976974 -1.2725861616000003 -1.0603408275 -0.8456186646 -0.6390859878 -0.45140891580000003 -0.2788215858 -0.1092507327 0.049064126400000005 0.1876887459 0.29818907640000003 0.3876496056 0.47203238070000003 0.5447637207 0.5990359761 0.6280413993000001 0.6380036505 0.6460416702 0.6521428035000001 0.6560884836 0.6576606342 0.6541548345000001 0.6434572257000001 0.6286781664 0.6129821664 0.5995340298 0.5893997112 0.5801971464 0.571293198 0.562087494 0.5519800548 0.5410975275000001 0.5299642566 0.5179047255 0.5042269368 0.48823879500000006 0.46838639610000005 0.44351265060000006 0.4145486256 0.3824514828 0.3481783839 0.31057743870000004 0.2674251126 0.22024097460000003 0.1706026689 0.12008764350000001 0.06837314940000001 0.013621871700000001 -0.0429397434 -0.1000319814 -0.1563751278 -0.2121100542 -0.26856424980000004 -0.3247451388 -0.3796166871 -0.43214295869999997 -0.4829754357 -0.5336540919 -0.5824861137 -0.6277188465 -0.6675996357 -0.7047417672000001 -0.7432906527 -0.7782072876 -0.804279717 -0.8162955936 -0.8162628282000001 -0.8151286941 -0.8131964184000001 -0.8105113233 -0.8071187310000001 -0.7952727636 -0.7638709536 -0.7186112432999999 -0.6655471875 -0.6107324391000001 -0.5531556852 -0.4841802999 -0.40718798640000003 -0.325866618 -0.2439037737 -0.1609962264 -0.07279942140000001 0.0178128018 0.1077771726 0.19403071470000002 0.276750891 0.3595112883 0.4399358265 0.5154845004 0.5836173048000001 0.6451205112 0.7042453812 0.7589277927 0.806922531 0.8459842833000001 0.8781049701 0.9091575441000002 0.9362794473000001 0.9563538465 0.9662642028 0.9675448983000001 0.9683521632000001 0.9689497884 0.9693315936000001 0.9694914966000001 0.9667407726 0.956786958 0.9419265738000001 0.9246517524000001 0.9074549205000001 0.8908763148000001 0.8722526184000001 0.8520970904999999 0.8310475773000001 0.8097416307000002 0.7883012871 0.7660427895 0.7431878439 0.7199940609000001 0.696718953 0.6733018944 0.6493643172 0.6252641883 0.6013855692000001 0.5781126195 0.5552248104 0.5320072872 0.5092800678 0.48791869470000004 0.4687986123000001 0.45126215820000004 0.4332722859 0.4166862246 0.4035076668 0.3957402069 0.3930406911 0.3909526326 0.38933633700000003 0.3882554712 0.3877738002 0.38976640740000007 0.39751022520000007 0.40920256800000004 0.4228398414 0.4364187453 0.4495574745 0.464645745 0.4808070333 0.49700373570000006 0.5121982485 0.526130901 0.5399508366 0.5532606522000001 0.5655824046000001 0.5764381506 0.5857256700000001 0.5941692351 0.6018578226 0.6088423464 0.6151734261 0.6208817670000001 0.6260210298 0.6307434657 0.6352051517999999 0.6395619690000001 0.6441161634000001 0.6490353879 0.653775678 0.6577659936 0.6604350003 0.6617608218 0.662864643 0.6637567644 0.6643785222 0.6646712526 0.6633832977 0.6578697834000001 0.6490736469000001 0.6381244116 0.6261516990000001 0.6126659901 0.5944861962 0.5726412882 0.5484070566 0.5230589976 0.49655973510000007 0.46661735880000005 0.43439582520000003 0.40126902480000004 0.3686108481 0.33666948809999997 0.3036251898 0.2705832459 0.23883533910000002 0.20967325020000002 0.18344719620000002 0.15838637400000002 0.1348454151 0.11333237940000002 0.0943552287 0.0783378531 0.06476385420000001 0.05252990130000001 0.040523442300000004 0.0276322194 0.013623147000000002 -3.29616e-05 -0.014296407300000001 -0.030297302100000003 -0.04916556180000001 -0.0725777154 -0.10233576180000001 -0.1376827614 -0.17771903910000003 -0.2215447236 -0.2703595779 -0.3287937258 -0.3945711492 -0.4649413203 -0.5371538094 -0.611262081 -0.6924781881 -0.7771234788000001 -0.8608717431 -0.9393968691 -1.0127228913 -1.0890034893 -1.1622777147 -1.2255287688 -1.2717398529000001 -1.2998442276000002 -1.3243933602000002 -1.3449923001000001 -1.3598985951000002 -1.3673694987 -1.3634343153000001 -1.3427845596 -1.3110071247 -1.2744052299 -1.2392817021 -1.206872307 -1.1673141687 -1.1270335239 -1.0938302055000002 -1.0755039483000002 -1.0763140581000001 -1.0877153382 -1.107158562 -1.1328873471 -1.1631453111 -1.2038924214 -1.2758840874000001 -1.3708305647999999 -1.478021688 -1.5867476838000003 -1.6940788938 -1.8165336903000002 -1.9456752771 -2.0707081416 -2.1808369674 -2.2742157087000003 -2.3710055832 -2.4611467302000003 -2.5317013293 -2.5697315601 -2.5702394238000004 -2.5558863147 -2.531239965 -2.4985827693 -2.4601974165000002 -2.4092220078 -2.3192868708 -2.2008358296 -2.0677310028 -1.9338343128000002 -1.8054121914 -1.6651891305000002 -1.5185737755000002 -1.3735721655 -1.2381902415000001 -1.1155785831 -0.9942170130000001 -0.8781823710000001 -0.7733234772 -0.6854889555 -0.6155377694999999 -0.5494984191 -0.4904122986 -0.44325464760000005 -0.4130007057 -0.40027811669999996 -0.39081617550000003 -0.38329514280000004 -0.37805483700000003 -0.3754352727 -0.3767182245 -0.38468580840000005 -0.3969915705 -0.41080473720000005 -0.42329473110000004 -0.43296121080000005 -0.44307875430000004 -0.4528587357 -0.46096120710000005 -0.46604582820000007 -0.46765319670000005 -0.46868717070000004 -0.46949394510000003 -0.47004781770000004 -0.4703228901 -0.46996266690000005 -0.46780436880000004 -0.4642915059 -0.46004534550000004 -0.45568695870000003 -0.4516459254 -0.44740045170000003 -0.44275522050000005 -0.4375905498 -0.4317862671 -0.4251880611 -0.4175414604 -0.408751308 -0.39874167450000003 -0.38743663050000005 -0.3744625131 -0.3586070025 -0.3401142696 -0.31940575200000004 -0.2969031816 -0.2724941358 -0.24432462270000002 -0.21292369560000002 -0.1791371727 -0.14381126460000002 -0.10721486340000001 -0.06756411870000001 -0.025520126400000002 0.017908939800000002 0.0617148081 0.1053879471 0.1503563004 0.19606991940000001 0.2416760208 0.2863217232 0.32948395739999997 0.3721185117 0.4140845145 0.45504607140000003 0.49466748420000006 0.5326479783 0.5691141027000001 0.6044488398000001 0.639036153 0.6732596133000001 0.7072436115 0.7401964806 0.7726425651000001 0.8052987798 0.8388822357 0.8738759772 0.9096137091000001 0.9461939238000001 0.9838681497000001 1.022887719 1.0636010829 1.1064312486 1.1508819282 1.196353044 1.2422443221000001 1.2883813407000002 1.3361732082 1.3847132844000003 1.432735785 1.4789751219000002 1.5228781092 1.5668687979 1.6098032439 1.6499360520000002 1.6855217289 1.7161835706 1.7471101841999999 1.7760887280000002 1.7996748129000002 1.8144241479 1.8187596774 1.8210950460000002 1.8229096998 1.8241599843 1.8248026374000001 1.8230499828000002 1.81011177 1.7876438289 1.7590500333 1.7277340608 1.6954640658 1.6554209211000002 1.6079065785 1.5547298058 1.4976989784 1.4375663271 1.3698414225 1.2953783232000002 1.2160918431 1.1338970904 1.0497298410000002 0.9597171069000001 0.8652823191000001 0.7688915154000001 0.6730108317000001 0.5790835152 0.48325943520000003 0.3870802332 0.2932035363 0.2042867754 0.1219278033 0.0418197357 -0.0351159741 -0.1067881284 -0.1711052352 -0.22689166410000003 -0.2784469419 -0.32588751330000004 -0.36830870010000005 -0.40480582410000004 -0.43496097930000005 -0.4614813333000001 -0.48505182030000005 -0.5058108594 -0.5238965754 -0.5395553955000001 -0.5536133217000001 -0.5662290798 -0.5774184639000001 -0.5871972681000001 -0.595825065 -0.6046132554 -0.6128567946 -0.6194756016 -0.6233894973 -0.6238435041 -0.6225111099 -0.6199738515 -0.6164270460000001 -0.6120659124000001 -0.6063137208 -0.5943658275000001 -0.5768744013 -0.5556807792 -0.5326264944 -0.5088041847 -0.48042179460000006 -0.4479208722 -0.4128465906 -0.3767444172 -0.3406363578 -0.3020943393 -0.26177622030000003 -0.2211498711 -0.1816828677 -0.1443589569 -0.1069101648 -0.070009065 -0.035111952 -0.0036749241 0.0234923994 0.049873059 0.07467156180000001 0.09597750840000001 0.1118804994 0.12122275860000001 0.1286550108 0.1349629389 0.1396886121 0.14237380530000002 0.1423132776 0.13764705300000002 0.1292415507 0.118519515 0.1069037883 0.0953496684 0.08126976779999999 0.064994193 0.0477324189 0.030693626100000003 0.014744331900000001 -0.0018746910000000002 -0.018672550200000002 -0.03447950130000001 -0.048125996100000006 -0.058859803800000006 -0.06919414830000001 -0.0788159925 -0.0865472535 -0.0912098484 -0.0918851688 -0.0902492532 -0.0871378155 -0.0829168668 -0.07795271250000001 -0.0722480013 -0.0631019421 -0.0509141943 -0.0369570168 -0.022502668500000003 -0.0085669749 0.0062424954 0.0219356505 0.037965092400000004 0.05378332500000001 0.06892751250000001 0.0838236051 0.0985721553 0.11309546790000001 0.12731594580000002 0.1411508907 0.1545464457 0.1676289636 0.18055216710000002 0.19346987700000004 0.206519139 0.21962628000000003 0.23272890840000002 0.24579769230000004 0.2588031036 0.2717727084 0.2851294158 0.2985699987 0.3116017989 0.3237321582 0.33472436130000005 0.3464543745 0.3580635285 0.3678726456 0.3742028424 0.37579794839999997 0.3761471844 0.37641568410000004 0.3766012893 0.37670144940000005 0.3762225252 0.3702170394 0.35891807760000005 0.34424212140000005 0.32810594670000004 0.31201686 0.29289717000000004 0.27052154100000003 0.24595671240000003 0.22026922740000002 0.19432069829999998 0.1666370745 0.1372555359 0.1068958422 0.07627785120000001 0.046014197400000005 0.015398953200000001 -0.015601529700000002 -0.046663030800000005 -0.0774613296 -0.1077060501 -0.1375937847 -0.1672308738 -0.1966202604 -0.22576498560000002 -0.2546739765 -0.2834086437 -0.3119310225 -0.34017371820000003 -0.36806904180000005 -0.3956120883 -0.4233900843 -0.4510592874 -0.4779759654 -0.5034964842 -0.5272107858 -0.5512920795 -0.574949385 -0.5962887837 -0.6134164551000001 -0.6248183238 -0.6342565248 -0.6426143505 -0.6491494782 -0.653119389 -0.6535718262000001 -0.647487468 -0.6355361412 -0.6195842964 -0.6014982861 -0.5826960477 -0.5584321899000001 -0.5285231676000001 -0.4950230967 -0.45998609310000005 -0.4251793302 -0.3880691793 -0.34857588510000004 -0.308051658 -0.2678489046 -0.22915747980000004 -0.19060153110000003 -0.15211081890000003 -0.1144519947 -0.07839141570000001 -0.04460391180000001 -0.012225516300000001 0.018950467500000002 0.048647201400000006 0.076587651 0.1025452053 0.1271187648 0.15044056830000002 0.1723516938 0.1926935136 0.21136939920000003 0.22920947280000004 0.2461392765 0.2616628167 0.2752839036 0.2866593834 0.2977980498 0.3084448428 0.31726167839999997 0.32291047260000005 0.32424924330000005 0.32394179790000005 0.3232666737 0.32225840190000005 0.320951808 0.31918747950000004 0.31365768060000004 0.30423841290000003 0.2923480062 0.2794048884 0.26667876780000005 0.252456426 0.23637656070000002 0.21916020690000002 0.20152859580000002 0.18413173800000002 0.1661787513 0.14761499400000003 0.1289401875 0.1106539551 0.093208734 0.0760558509 0.0591431166 0.042807897 0.027387459900000004 0.01318464 -0.0002647719 -0.013083597 -0.025099866 -0.036141609600000006 -0.0460542222 -0.0551134629 -0.0635032692 -0.0712641564 -0.07843673790000001 -0.0850537791 -0.09102404700000001 -0.09648949230000001 -0.10168820370000001 -0.1068580737 -0.11221659 -0.11748436380000002 -0.12265511670000001 -0.1279395675 -0.13354843500000002 -0.1396873368 -0.1463767758 -0.15355494900000002 -0.1611936036 -0.1692643887 -0.17775357030000002 -0.18696565080000002 -0.19685540610000002 -0.2071853361 -0.2177175483 -0.2282357322 -0.2390809815 -0.2502440748 -0.2614441518 -0.2724006465 -0.2828484927 -0.2930079249 -0.30296968560000004 -0.3126326337 -0.32189543190000003 -0.3306562524 -0.3388596687 -0.3466473372 -0.35420074290000003 -0.3617017632 -0.3693192282 -0.37683751410000005 -0.3842450451 -0.3917184012 -0.39943445670000005 -0.4075724403 -0.4162956885 -0.42544890900000004 -0.43479038340000004 -0.444078099 -0.45311634630000003 -0.46301757930000004 -0.47342746080000003 -0.4830966873 -0.49077575910000004 -0.4952896344 -0.4983349527 -0.5009675643 -0.5030098101 -0.5042835405 -0.5044975947 -0.49959602820000004 -0.4888551573 -0.47395867230000005 -0.456590754 -0.43828833510000004 -0.41485999500000004 -0.38491340040000005 -0.35009800469999997 -0.31206355560000004 -0.27235002690000004 -0.22798322280000002 -0.17812026810000003 -0.1243447911 -0.068240322 -0.0113041611 0.0486776124 0.11205472500000001 0.1771029711 0.24209824320000004 0.3054007998 0.3691784547 0.4336289775 0.4967574066 0.5565689766 0.6111754587 0.6637626504 0.7148796174000001 0.7620865146000001 0.8029434969 0.8351662076999999 0.8643232935 0.8919867087000001 0.9150285348 0.9303212457000001 0.9348775983000001 0.9341460666 0.9324055764 0.9298093599000001 0.9265106493 0.9225783108000001 0.9136914318000001 0.899216973 0.8817537996000001 0.8639004825 0.8481950649 0.8330530356 0.8174444427 0.8024493672 0.7891480863000001 0.7785885042 0.7695324027 0.7611798744000001 0.7539750180000001 0.7483620302999999 0.7447719627 0.7425433269 0.7408870065000001 0.7395048756 0.7380990045 0.7363774476 0.7345371897 0.7326823149 0.7306375185 0.7282277900999999 0.7252698788999999 0.721049715 0.715501179 0.7090642494 0.7021789047000001 0.6952728609 0.6877092528000001 0.6793399494000001 0.6707587500000001 0.6625592577 0.6553179081 0.6480181890000001 0.6405109884 0.6338325366 0.6290194563 0.6270870825 0.626619636 0.6262483275 0.6259791411 0.6258180609000001 0.6257898081 0.6278854203 0.6326821179000001 0.6390958959 0.6460430436 0.6524579007000001 0.6595918308 0.6678342909 0.6758823168000001 0.6824333367000001 0.6862000824000001 0.6883505325 0.6902004042000001 0.6916397274 0.6925589244000001 0.692823402 0.6887270403000001 0.678804912 0.6646881258 0.6480075942000001 0.6303662712 0.608342625 0.5798172051 0.5463895320000001 0.5096594205 0.4712064768 0.4285817325 0.38036921220000003 0.32820512580000005 0.2737255851 0.2185522812 0.16100711550000002 0.10019767230000001 0.0377713449 -0.0246242772 -0.0853522974 -0.1455658812 -0.206081613 -0.26564950260000003 -0.32301926550000004 -0.3769459146 -0.4279960755 -0.47711572650000006 -0.5241248541 -0.5688435429 -0.6110908965 -0.6504467526 -0.6873662952000001 -0.7228524987 -0.7579084356 -0.793532862 -0.828988164 -0.8637556868999999 -0.8987133276000001 -0.9347392773000001 -0.9727114329000001 -1.0131556104 -1.0555925913 -1.0993732479 -1.1438487468 -1.1883742767 -1.2349065402 -1.2836408544000002 -1.3319255763 -1.3771095534000002 -1.4165503641000001 -1.4551214202 -1.4947100676 -1.5297264702 -1.5545804976 -1.5636900636 -1.5617811357 -1.5565814433 -1.5485440122 -1.5381215739 -1.5257593062 -1.4999246712 -1.45432269 -1.3954344372 -1.3297411836000002 -1.2637198836 -1.1927943684 -1.1115910143 -1.0241838162 -0.9346471614 -0.8470536714 -0.7591171257 -0.6682656366 -0.5776095627000001 -0.4902591645 -0.40932440820000004 -0.332752257 -0.2580861888 -0.18753835860000004 -0.1233210195 -0.0676462284 -0.018034311600000002 0.0283967127 0.0701727939 0.10581997950000001 0.133864317 0.1571524722 0.1785965436 0.19682048250000003 0.21044833830000004 0.21810406229999998 0.2220176637 0.22531048830000003 0.2278410759 0.2294678682 0.23004950310000002 0.2282902758 0.22355204580000002 0.2167599942 0.2088396945 0.2007166221 0.1917210483 0.18077014530000002 0.16830791369999998 0.1547791389 0.1406281158 0.12543330870000002 0.1086511455 0.0906479316 0.07179026670000001 0.052444848599999996 0.0322152552 0.010731159 -0.0114800544 -0.0338905089 -0.0559724265 -0.07823798729999999 -0.10111294529999999 -0.1237361787 -0.1452454866 -0.16477866810000003 -0.18355873590000002 -0.2025420669 -0.21997993050000003 -0.2341212417 -0.24321452310000002 -0.24871479390000004 -0.2535419025 -0.2573942895 -0.25996490190000004 -0.260946981 -0.2580335091 -0.2498474565 -0.23813647470000002 -0.22465302210000002 -0.21114975330000002 -0.19640767770000003 -0.17852914890000002 -0.1591879491 -0.1400656104 -0.1228442535 -0.1058779566 -0.0875039247 -0.070611399 -0.058101785100000004 -0.0528762924 -0.052894146600000004 -0.0530121609 -0.053210519100000006 -0.05348824020000001 -0.053844048900000004 -0.058752678600000004 -0.0721085031 -0.09097538940000001 -0.11239317 -0.1334016774 -0.1547981703 -0.1794081249 -0.2057021622 -0.2321309889 -0.25714531170000005 -0.2812308237 -0.30575582370000004 -0.32952162780000005 -0.3513167991 -0.3699298026 -0.386308971 -0.402172722 -0.4163294349 -0.42757100820000005 -0.4346894385 -0.4387367502 -0.44224166700000006 -0.4450243716 -0.4468868982 -0.4476311829 -0.4465832787 -0.44342651880000006 -0.43886202390000006 -0.4335971931 -0.42833903310000004 -0.4229474571 -0.4166695476 -0.40979381670000004 -0.4026173112 -0.39543737219999997 -0.38826979380000004 -0.3808606932 -0.37326981330000003 -0.3655597419 -0.35779345920000005 -0.34994879460000006 -0.34196119830000005 -0.3338899227 -0.3257951031 -0.3177371691 -0.3096723681 -0.3015306567 -0.2934154323 -0.2854315638 -0.2776840182 -0.27012492270000005 -0.2626332219 -0.2553272244 -0.24832749510000002 -0.24175489320000002 -0.23553623610000002 -0.22949651340000002 -0.2237648247 -0.21847429170000002 -0.21375774180000004 -0.2094750882 -0.20536067610000003 -0.2016030537 -0.1983966552 -0.1959358167 -0.1940301261 -0.19223626950000003 -0.1907149347 -0.1896353442 -0.1891666224 -0.1893047472 -0.1897844562 -0.19051451640000003 -0.1914073245 -0.19237517910000002 -0.19360878660000003 -0.1953794916 -0.1974202659 -0.1994558409 -0.2012112423 -0.2027420928 -0.2043615276 -0.2058447015 -0.2069577441 -0.2074662945 -0.20711225160000002 -0.20585088180000002 -0.2038515057 -0.201285504 -0.19832455170000002 -0.1941854184 -0.1875449313 -0.178881426 -0.168706494 -0.1575318249 -0.1447135884 -0.1287104373 -0.11003533650000001 -0.089243532 -0.06689026980000001 -0.042373608300000004 -0.014231072700000002 0.016851225600000002 0.0501412644 0.08490702150000001 0.1216002474 0.16155314010000002 0.2038360059 0.24746823720000002 0.2914693245 0.3361383747 0.38276039970000003 0.4301288676000001 0.4769780922 0.5220426816 0.5657160168 0.60970131 0.6524046324 0.6921500436000001 0.7272613089000001 0.7590336426000001 0.7908678774000001 0.8198917434 0.8430723810000001 0.8573765382 0.8638789986000001 0.8692624323 0.87350202 0.8763633027000001 0.8776121157000001 0.8741470275000001 0.8616066102000001 0.8426743893 0.8202221442000001 0.7971212619 0.7731783873000001 0.7443030447 0.7119975375 0.6779474199000001 0.6438386385000001 0.6097841064 0.5738751900000001 0.5371490025 0.5007431115000001 0.4657952808 0.43232159880000004 0.39894572250000004 0.3665016 0.3359009727 0.30805548390000004 0.2827696203 0.2584805508 0.2358836082 0.21575633310000003 0.1988760699 0.1848805353 0.1719119115 0.1604332305 0.1509963048 0.1441528488 0.139679685 0.136036251 0.13304498580000002 0.13058826750000002 0.12854827800000002 0.1269206028 0.125752428 0.12475779210000001 0.1236388635 0.1220980068 0.11965639590000002 0.1159073082 0.1111307211 0.10562956740000001 0.09970648560000002 0.0930647232 0.0848104911 0.0756091035 0.0661892472 0.0572801976 0.04852516500000001 0.0385347591 0.0288699471 0.021215694599999998 0.017256771 0.0169363764 0.0168216975 0.016737037200000002 0.016682787900000003 0.016659243900000002 0.018505976400000002 0.025848369 0.0370560978 0.050263398900000006 0.0636042141 0.07678885410000001 0.0922867902 0.10911123450000002 0.1260887148 0.1420456608 0.15690153240000002 0.1722788055 0.18711594 0.2002087584 0.21035318130000003 0.21761189460000002 0.22438599390000002 0.23022058950000002 0.2344946103 0.23658678900000002 0.23619870540000001 0.2341383111 0.2309668362 0.22721362830000003 0.223408035 0.2193190308 0.2137688271 0.20787399809999998 0.2028756069 0.20001442230000002 0.1995184287 0.19923315390000002 0.1990180206 0.1988767566 0.19881299160000002 0.19977594120000003 0.20389574880000003 0.2102799006 0.2178629325 0.2255795766 0.233110125 0.24180855390000003 0.2513389689 0.261244224 0.27106687890000003 0.2805878763 0.2902280652 0.2999558574 0.3097020924 0.31939721730000004 0.3289455846 0.338313546 0.3476604159 0.357154632 0.3669645339 0.37715967450000004 0.38757583440000004 0.398286 0.4093816005 0.4209540651 0.43312484160000003 0.4459673088 0.4593529557 0.4731434613 0.48720001409999997 0.5015429208000001 0.5164656966 0.5317390818000001 0.5470965387000001 0.5622713334 0.5772065679 0.5922878733 0.6072790248000001 0.6218947476000001 0.6358497669000001 0.6491270133 0.6622567173000001 0.6749209368000001 0.6867351198 0.6973145181 0.706922334 0.7168979268 0.7261850538000001 0.7335468702 0.7377467274 0.7386322761 0.7391383740000002 0.7395225336000001 0.7397777898000001 0.7398974718 0.7384978791 0.7316183223 0.7203846951 0.7063354017000001 0.6910088463 0.6744797811000001 0.6530468931 0.6273938412000001 0.5986198359 0.5678236953 0.5350265109 0.49758105420000004 0.45633049470000003 0.41244575400000005 0.3670981461 0.3205257597 0.2706316092 0.2184214158 0.1651989285 0.1122678963 0.0600355323 0.0065807442 -0.0470247255 -0.09941159700000002 -0.1492102962 -0.19603362240000002 -0.2421507267 -0.286554024 -0.3278978766 -0.3648363525 -0.3971537298 -0.4278283245 -0.4560880896 -0.4807583757 -0.5006645334000001 -0.5156869788 -0.5290136676 -0.5405893695 -0.5499802863000001 -0.5567527179 -0.5608109187 -0.5634947385000001 -0.5655276648 -0.5675265504 -0.5701082481 -0.5737436379 -0.578257317 -0.5837258034 -0.5902725069 -0.5980209354 -0.6077744298000001 -0.6218424603 -0.639371655 -0.6591852063 -0.6801065028 -0.7020151758000001 -0.7277263029000001 -0.7557304194000001 -0.7840265796000001 -0.8106136416 -0.8353579932 -0.8630273925 -0.8900813124 -0.9120463929000001 -0.9244491759000001 -0.9255816423000001 -0.9246651921000001 -0.9229621761000001 -0.9205264512000001 -0.9174117762 -0.9105554691 -0.8885733192 -0.8548014132 -0.8142873885000002 -0.7720792749 -0.7305230358 -0.6820070922000001 -0.6284933460000001 -0.573310134 -0.5197854987 -0.4693626873 -0.41694687630000005 -0.3649872303000001 -0.31696728030000004 -0.2763705573 -0.2442226968 -0.21275898570000001 -0.18412487100000002 -0.1618663734 -0.14952951360000002 -0.14880847860000002 -0.1528438221 -0.1599252687 -0.1693053945 -0.1802362851 -0.19374063300000002 -0.2163906477 -0.2458906911 -0.2787642954 -0.3115348947 -0.3421892808 -0.3749424183 -0.40868253990000003 -0.4414054626 -0.4711071996 -0.49701727349999997 -0.5230692 -0.5477010309 -0.5685116706 -0.5830999254 -0.5904789093 -0.5962108923 -0.6009198885 -0.6043169934 -0.6061134006000001 -0.6052155894 -0.5980730265 -0.5859313857 -0.5706980253 -0.5542800093 -0.5376469581000001 -0.5174409087 -0.4939762716 -0.4682428758 -0.44123064840000004 -0.4134951297 -0.38351243430000004 -0.35144207280000006 -0.3177667953 -0.28296876330000004 -0.2472696828 -0.2097418221 -0.17067398760000002 -0.13056903990000002 -0.08993013390000001 -0.0489791718 -0.006751045800000001 0.036267668100000004 0.07934180850000001 0.1217363121 0.16308918990000001 0.20469163410000002 0.24592934250000004 0.28584868500000005 0.32349563910000007 0.35843689710000004 0.39263544 0.42540868800000003 0.45558483660000004 0.48199217940000005 0.504307575 0.5260653702 0.5461872498000001 0.5627490804 0.5738265324 0.5785215003 0.5817446739 0.5843329443 0.5861724174 0.5871492972000001 0.5864876127 0.5806931399999999 0.5706926298 0.5581787976 0.5448442608 0.5317671384 0.5164649118 0.49909493340000005 0.4804406298 0.4612856238 0.4421663262 0.4221352872 0.40129462890000006 0.3800072232 0.3586355496 0.3374386902 0.3160294443 0.2944487196 0.2728492578 0.2513840949 0.23015878650000002 0.20898968940000004 0.1879126101 0.16701780060000002 0.14639590530000002 0.12608773380000002 0.10587982050000001 0.08588154690000001 0.0662691006 0.0472185711 0.028799805600000002 0.0105292692 -0.007351614 -0.024450640200000002 -0.0403752132 -0.0549761229 -0.0694238004 -0.08323892910000001 -0.0955855008 -0.10562740920000001 -0.1129242834 -0.11957585580000002 -0.1255210101 -0.1301418144 -0.1328204349 -0.1329606198 -0.1305261702 -0.1260734112 -0.1201868226 -0.1134508842 -0.10602069210000001 -0.0953952849 -0.08190633870000001 -0.0665757612 -0.050425362 -0.034148904300000005 -0.0161466714 0.0033426594000000006 0.023562639000000003 0.043757014500000004 0.0634166469 0.08371432170000001 0.1042553826 0.12422481480000001 0.1428078978 0.15953169150000002 0.17620251120000002 0.1922309721 0.20640514680000002 0.2175131079 0.2247917355 0.23097890250000003 0.23637901320000002 0.2405153016 0.24291100170000002 0.2430089055 0.2401096581 0.23485875750000001 0.2281301766 0.2207980845 0.2134169424 0.204140214 0.19331036640000002 0.1819114407 0.1709270856 0.1610895195 0.1510868511 0.14117355180000002 0.1321124472 0.1246665591 0.1193512068 0.11458796130000001 0.11030452290000001 0.10694381310000001 0.1049485572 0.1046338524 0.10503988830000001 0.10569392100000001 0.1063710072 0.10684630170000001 0.106901532 0.1064693034 0.1056113208 0.1043908587 0.10287119160000001 0.10089006210000001 0.0965341278 0.0899375895 0.0818285454 0.07293489750000001 0.0637576425 0.0527540598 0.0400296069 0.0262661769 0.012145368600000001 -0.0018052362 -0.0165167046 -0.0318414942 -0.0472303431 -0.0621337932 -0.0761152995 -0.0898634259 -0.10332137250000001 -0.11613156480000002 -0.1279366245 -0.1384645203 -0.1483288677 -0.1575805806 -0.16603356330000002 -0.1735018182 -0.17986978350000002 -0.18572409720000002 -0.1910911482 -0.1957838598 -0.19961544960000002 -0.2024788905 -0.2050735374 -0.20741645970000003 -0.20926819530000002 -0.210389184 -0.21056752980000001 -0.20999492009999998 -0.20886078600000002 -0.20728804680000001 -0.20539991610000002 -0.2032061058 -0.19957522860000002 -0.1945108161 -0.1884268503 -0.1817374113 -0.17475033690000003 -0.166569876 -0.1571752314 -0.1469234871 -0.13617162900000002 -0.1252013022 -0.11341635300000001 -0.1008675972 -0.0878889672 -0.0748139049 -0.0619196409 -0.048790231200000006 -0.0354715866 -0.022227498000000002 -0.009321560100000001 0.0030257964 0.015149190600000001 0.0270375372 0.0385068006 0.0493730433 0.0594911754 0.0692123949 0.0785302272 0.0872703486 0.0952585335 0.1023793182 0.10922669820000001 0.1157147379 0.12147693570000001 0.12614688810000002 0.1294448139 0.132289812 0.1348396272 0.1368521487 0.13808526570000001 0.13827322530000002 0.13699262790000002 0.1344221136 0.130902678 0.1267754148 0.12225241620000002 0.11577193020000001 0.10722261329999999 0.0971803125 0.0862208748 0.07480625310000001 0.061717947300000006 0.0469219167 0.031005093600000002 0.0145545084 -0.0019456173 -0.0195245487 -0.038002860900000004 -0.056598991200000004 -0.0745310826 -0.09116207370000001 -0.1080133974 -0.12475808640000001 -0.1401642009 -0.1529998992 -0.1622349351 -0.17026540110000002 -0.1775775789 -0.18343110780000002 -0.18708572520000002 -0.18780489630000002 -0.185335425 -0.1803495906 -0.1736240508 -0.16593556140000001 -0.1578903804 -0.14722063200000002 -0.133871184 -0.1190040309 -0.1037810691 -0.08924784840000001 -0.074217555 -0.0585886554 -0.043070805000000004 -0.0283736592 -0.015130747800000002 -0.0024736896000000005 0.0097152354 0.0209919285 0.030912291 0.03908912220000001 0.046320563700000005 0.0528873777 0.0586366263 0.0634149792 0.0670914729 0.0700531119 0.0725720256 0.074754162 0.0767056653 0.0785248317 0.08014387410000001 0.0815867289 0.08294590439999999 0.08431371270000002 0.08578374120000001 0.0874174005 0.08912129939999999 0.0907712433 0.09224293950000001 0.0934272027 0.0945537831 0.09563827860000002 0.09654383970000001 0.09713361690000001 0.09727105500000001 0.09689327190000001 0.09610739280000001 0.09504398879999999 0.093833631 0.0925791282 0.09076653450000001 0.0884726622 0.0861167907 0.0841179051 0.08286693390000001 0.08194106610000002 0.0811117287 0.0804525948 0.080036847 0.07997798700000001 0.08132558670000001 0.084177648 0.08807624010000001 0.09256362840000001 0.0972354447 0.10317834270000001 0.1106259966 0.11909506770000002 0.1281025116 0.1372002075 0.1469958849 0.1576116783 0.16868442150000001 0.1798510464 0.1907675163 0.20171979270000004 0.2128015611 0.22383908640000003 0.2346585354 0.24509196090000002 0.25520175450000004 0.265083858 0.2747640717 0.2842681959 0.29362006890000003 0.3027770172 0.3117514014 0.3205953126 0.3293610381 0.33810331770000007 0.34693153290000006 0.35576592840000004 0.3644510157 0.37283130630000005 0.3807734823 0.38886418170000003 0.39697842510000003 0.4045079925 0.41084495820000005 0.4154204403 0.41924830230000004 0.4227637158 0.4256200935 0.4274712405 0.4279503609 0.4260763566 0.4219020054 0.4160405304 0.4091052528 0.4016472984 0.3915729189 0.3782350467 0.36250127820000005 0.3452391117 0.3272683689 0.3071828844 0.2844888228 0.2598979977 0.2341219284 0.20783770110000002 0.18004940460000002 0.1505474973 0.12008087460000001 0.0893987262 0.059217868800000004 0.0286199883 -0.0025043949 -0.033294159000000004 -0.0628880841 -0.09046114920000001 -0.1171651464 -0.1432617084 -0.1678421349 -0.18999772560000003 -0.20885843160000003 -0.22587652530000002 -0.241736058 -0.2558079144 -0.2674628811 -0.27609293430000004 -0.2825994168 -0.2879919738 -0.2926130724 -0.2968053759 -0.30089889270000003 -0.3044393217 -0.30743706150000005 -0.3104377443 -0.31398710040000005 -0.31863861000000004 -0.3253067613 -0.3340330506 -0.3443774013 -0.3558996387 -0.36818725230000005 -0.3827878677 -0.3999617442 -0.418527954 -0.4373053731 -0.45515339280000006 -0.47406471840000003 -0.49414088340000006 -0.5131877832 -0.5290115094000001 -0.5394662226 -0.5470610265 -0.5538650463 -0.5593209759000001 -0.5628716073 -0.5639235336 -0.5588869815 -0.5471464716000001 -0.5308093881 -0.5119834095 -0.4927253985000001 -0.4696856325 -0.44120965500000003 -0.40929262380000003 -0.37592950050000007 -0.34308571860000003 -0.30913301430000006 -0.27318946860000004 -0.23671353420000002 -0.20116376190000002 -0.16797633570000003 -0.1356843663 -0.1036539315 -0.0732770703 -0.0459459198 -0.023020440300000004 -0.0014735600999999999 0.0196532559 0.0378669924 0.050675026500000005 0.0556208361 0.0565165872 0.0572229072 0.057731948100000006 0.0580360581 0.0580986459 0.053226117 0.0416770983 0.0258527835 0.0081542682 -0.009035991 -0.027348808500000002 -0.0483520185 -0.0709626951 -0.0940980105 -0.1166823963 -0.1393849926 -0.1627497639 -0.1860965829 -0.20874542040000002 -0.23001987690000003 -0.2503084284 -0.2700441864 -0.28894354380000004 -0.3067231878000001 -0.3231005904 -0.3382436007 -0.3524771259 -0.3658726809 -0.3785015844 -0.3904353513 -0.4016738835 -0.4122696645 -0.42234894900000003 -0.432038286 -0.4414641264 -0.45073065240000004 -0.4597737066 -0.46847301840000005 -0.4767084153 -0.48436060770000006 -0.49185574200000004 -0.4992798519 -0.5061497949 -0.5119823304000001 -0.5162959836000001 -0.5197502808000001 -0.5229615843000001 -0.5256218601 -0.5274233685 -0.5280577812 -0.5272061751 -0.5250114819 -0.5218343172 -0.5180350023 -0.513973368 -0.5088335166000001 -0.5020049718 -0.4939573383 -0.485160417 -0.47608332210000004 -0.46641380130000004 -0.4557170754 -0.44417659140000004 -0.43197579630000005 -0.4192981371 -0.4059860652 -0.39183592500000003 -0.37692452880000005 -0.3613285908 -0.3451249233 -0.32813410140000004 -0.3102299685 -0.2915465292 -0.27221769 -0.2523773574 -0.2318077494 -0.21037358610000004 -0.1883112885 -0.1658572776 -0.14324787630000002 -0.1203192576 -0.0969055344 -0.0732284127 -0.049509402300000005 -0.0259702092 -0.0025617834 0.0208640061 0.04423407480000001 0.0674757306 0.0905157909 0.113333949 0.13598131500000002 0.15849163530000002 0.1808982639 0.2032349472 0.22555250100000002 0.2478309129 0.2699948421 0.291969144 0.31367847779999997 0.3353524956 0.3570593769 0.37845027810000004 0.3991762575 0.41888807910000003 0.4380445566 0.4569842331 0.47507357880000006 0.49167857340000004 0.5061653928000001 0.5194961037 0.5325229008000001 0.5441895414 0.5534388018 0.5592136545 0.5626069335 0.5655525822 0.5678805933 0.5694191937 0.5699968065000001 0.5685393348000001 0.5644910421 0.5586894081 0.5519728935 0.5451803514000001 0.5378673888000001 0.5291202042 0.5193791685 0.5090871051 0.49868673930000007 0.4881091068 0.4769784846 0.465407982 0.4535112969 0.44140251960000004 0.4290522201 0.4163539599 0.4033471752 0.39007179270000003 0.3765677391 0.3627224937 0.3484726839 0.3339919467 0.31945440960000004 0.3050344944 0.2905164792 0.2757230973 0.26104890690000004 0.24689003580000002 0.233642808 0.2209240449 0.20827679670000002 0.19632841290000003 0.18571016700000004 0.1770533325 0.16960155840000002 0.16229938680000003 0.1559741931 0.1514611026 0.1495954368 0.149776137 0.1503678762 0.15129246870000002 0.1524802635 0.15386151150000002 0.1562509332 0.16036652250000002 0.16547684580000002 0.1708429158 0.17572603950000001 0.18017144100000002 0.1847891061 0.18928316520000002 0.1933515684 0.19669206960000002 0.19935901620000002 0.2017395108 0.2038447368 0.2056826403 0.2072611674 0.20855147670000002 0.2095929063 0.2105320176 0.2115162549 0.21269276820000002 0.21416927130000002 0.2158941636 0.217780038 0.2197394874 0.221685399 0.2238757758 0.22648778640000003 0.2290253391 0.2309865543 0.2318696505 0.2317268169 0.23121757980000002 0.23039422650000002 0.22930149060000002 0.2279841057 0.2254114332 0.2203776279 0.2135871459 0.2057642595 0.19763324100000002 0.18884622780000002 0.1783623789 0.1667363517 0.1545422274 0.14235398910000002 0.1300648059 0.1170870588 0.1038497391 0.0907952778 0.0783660078 0.066517686 0.054800818200000004 0.0434698758 0.0327900231 0.0230259339 0.0141110964 0.0056669427 -0.0022153923 -0.0094374162 -0.0159006366 -0.021681865800000002 -0.0270264519 -0.0319258602 -0.0363673377 -0.0403378371 -0.0439099524 -0.0472118022 -0.050226022800000006 -0.052932601800000006 -0.0553113306 -0.057437059500000005 -0.059428980000000006 -0.06122656440000001 -0.0627662439 -0.0639842535 -0.0649693737 -0.06591044700000001 -0.0667183986 -0.0672993468 -0.0675589194 -0.06755342580000001 -0.0675138915 -0.06744963600000001 -0.0673648776 -0.0672636384 -0.067082742 -0.0667357623 -0.0662828346 -0.0657867429 -0.0653106636 -0.06487872930000001 -0.0644419881 -0.06399063 -0.0635161203 -0.06300982620000001 -0.0624756717 -0.061921602900000004 -0.06132701880000001 -0.06067082790000001 -0.0599317425 -0.05907621240000001 -0.0580780449 -0.0569501892 -0.05570618310000001 -0.054359564400000004 -0.0528655014 -0.0511469856 -0.04925895300000001 -0.0472591845 -0.045205657200000006 -0.0430667829 -0.040745638800000004 -0.0383369895 -0.0359410932 -0.0336583062 -0.031435164 -0.029111665499999998 -0.0268714539 -0.0249078843 -0.0234143118 -0.022345904700000002 -0.021348718200000002 -0.0204991722 -0.019887813 -0.019605285 -0.019838959200000002 -0.020741675400000003 -0.0221503914 -0.023893726500000004 -0.0258003 -0.0280216764 -0.0310551246 -0.0347138622 -0.038788249500000004 -0.043068352500000004 -0.0475769304 -0.052649289 -0.0581687874 -0.064001421 -0.07001377380000001 -0.0762100641 -0.08278050780000001 -0.08963867880000001 -0.09668755620000001 -0.10383002100000001 -0.11107235160000001 -0.11854757160000001 -0.1261629765 -0.1338173271 -0.14140938420000002 -0.1489654386 -0.1566415674 -0.1642829688 -0.171723069 -0.1787953923 -0.1855912698 -0.1924433586 -0.19901851110000002 -0.2049574851 -0.2099009403 -0.2140037766 -0.2180673729 -0.2216788263 -0.2243732409 -0.22568572080000002 -0.2254213413 -0.2241070956 -0.2219666517 -0.21920219370000002 -0.21601551330000002 -0.21179682090000002 -0.2050115382 -0.1962528759 -0.1862092017 -0.17556898140000002 -0.16427364930000002 -0.15107341140000002 -0.1364111892 -0.1208159379 -0.10481622030000001 -0.088420473 -0.0708366366 -0.0525200913 -0.0339905709 -0.0157677111 0.0021030678 0.0203150385 0.0383970267 0.0558162513 0.07203973500000001 0.08708444910000002 0.10184153400000001 0.1158238251 0.1284690132 0.1392144948 0.148281093 0.1570903749 0.164992428 0.1712220723 0.17501402970000002 0.1764869031 0.17762584409999999 0.1785168864 0.17912157480000002 0.1794016503 0.17888250510000003 0.17663071770000002 0.1731540537 0.16903807199999998 0.1648683315 0.160848684 0.15629301810000001 0.15131414880000002 0.1460827701 0.140769576 0.13546383750000002 0.1300140882 0.1243951164 0.1185927957 0.11259349020000001 0.10639504170000001 0.10000510200000001 0.0933865893 0.08649967500000001 0.07930453050000001 0.071747397 0.0637864839 0.055461031200000004 0.04681439910000001 0.0378897516 0.028649124 0.0189384012 0.0088808949 -0.0013818366000000002 -0.011708333100000001 -0.0220942782 -0.032781684600000006 -0.0435859281 -0.054292169700000004 -0.0646855704 -0.07475121900000001 -0.08485463610000002 -0.0947419389 -0.1041134319 -0.1126693215 -0.12046748670000001 -0.12822651 -0.1354953276 -0.1417363515 -0.14641160130000003 -0.149498514 -0.1522646397 -0.1546131537 -0.1563281379 -0.1571937723 -0.1568297232 -0.154790028 -0.1514691468 -0.1473159852 -0.14277925260000002 -0.1378029339 -0.1311781428 -0.12326539680000001 -0.1145603952 -0.1055586411 -0.0964116009 -0.08638529040000001 -0.0757388898 -0.06482408760000001 -0.0539928666 -0.0433654974 -0.0324721791 -0.0215445258 -0.0108800748 -0.0007761672000000001 0.0086814576 0.0179585784 0.0268672356 0.0351563913 0.042575105700000004 0.049091398200000004 0.055256787 0.0609360903 0.06592594680000001 0.07002289710000001 0.07324960230000001 0.0762319404 0.07886111850000001 0.0809536896 0.08232669719999999 0.0829831824 0.08349987510000001 0.08391513240000001 0.0842065875 0.0843517755 0.0842986053 0.0839630052 0.08342590770000001 0.08278168500000001 0.0821246112 0.0815038344 0.0808102674 0.08005519170000001 0.07926480000000001 0.0784656774 0.0776695959 0.0768423186 0.07599600990000001 0.0751481316 0.07431643980000001 0.0734913207 0.0726080283 0.0717308181 0.07093630620000001 0.0703013049 0.0698499468 0.0694311579 0.0690628905 0.06878458080000001 0.06863586120000001 0.0687069837 0.0691862022 0.0699999417 0.07104833640000001 0.0722313243 0.0735749019 0.0754866747 0.07788080520000001 0.080611713 0.08353401390000001 0.08660817359999999 0.0901465425 0.09406750140000002 0.0982384191 0.10252666440000001 0.10687896900000002 0.11151027000000001 0.11633522040000001 0.1212287427 0.1260658575 0.1307919231 0.1355929371 0.14038031520000002 0.1450285875 0.149412186 0.153496089 0.15754104630000001 0.16142119559999998 0.1649593683 0.16797888630000002 0.17046356310000002 0.17292881610000002 0.1751839389 0.1769430681 0.1779205365 0.17797998510000002 0.1776686157 0.1771092495 0.17634652200000003 0.1754249706 0.17417821770000003 0.1717641729 0.16837795710000003 0.16435409130000003 0.16002748890000001 0.15554402460000002 0.1502730135 0.1443069639 0.13785571170000002 0.1311289947 0.1242253053 0.1167868728 0.10890787320000002 0.10075605750000001 0.0924986862 0.08423003340000002 0.0757272159 0.0670556664 0.0583303581 0.049666068 0.0411369597 0.032621193 0.0241360335 0.015725822400000002 0.007434999000000001 -0.0007021998000000001 -0.0087165774 -0.016625889900000003 -0.024442596 -0.0321790563 -0.039841647300000005 -0.0474132015 -0.054904019400000004 -0.0623295027 -0.0697046607 -0.0770475438 -0.0843713955 -0.09164845349999999 -0.09884683530000002 -0.1059346584 -0.11290279950000001 -0.1198317987 -0.1266737832 -0.13335988680000002 -0.1398212433 -0.1460144925 -0.1520327313 -0.15787350719999999 -0.1635136686 -0.1689300639 -0.1740894372 -0.1789603965 -0.1836335862 -0.1882138752 -0.1928062305 -0.19746264510000003 -0.20199319740000002 -0.2064935349 -0.2111116905 -0.2159957952 -0.2212724961 -0.2268978444 -0.232838388 -0.23907588030000002 -0.24559178040000001 -0.25243425540000003 -0.2598928965 -0.26775727920000003 -0.2757356541 -0.28353636990000003 -0.2910482793 -0.29897858520000004 -0.3069017298 -0.31418173080000006 -0.3201825078 -0.3245578659 -0.3286064529 -0.33224596289999997 -0.33507742320000006 -0.33670235160000006 -0.3367304082 -0.3351280428 -0.3323181645 -0.3287518371 -0.32488022250000004 -0.32086587240000003 -0.3154072941 -0.3090396231 -0.3026714616 -0.2972114118 -0.293270931 -0.2895635358 -0.2861492634 -0.2834431749 -0.2818606257 -0.2818689642 -0.28389963420000003 -0.28751373630000004 -0.2921562207 -0.2972725281 -0.3026209401 -0.3097523196 -0.3182502321 -0.3272515938000001 -0.3358933209 -0.34361124030000006 -0.3517084143 -0.3597694875 -0.3669510942 -0.372410163 -0.3756070458 -0.37817726580000005 -0.3803707818 -0.38201827320000004 -0.38295012510000004 -0.38289891690000005 -0.381204828 -0.3782202336 -0.3744858609 -0.3705425352 -0.3667807926 -0.36248832900000005 -0.35770771980000005 -0.3527108001 -0.3477697974 -0.3431192688 -0.3386214819 -0.334165878 -0.3296869263 -0.3251191941 -0.32042716920000003 -0.3157628085 -0.311041746 -0.3061229139 -0.30086504820000004 -0.2951344386 -0.2889096993 -0.28222389000000003 -0.2751055578 -0.2675835441 -0.25964489970000004 -0.2510194572 -0.2418020793 -0.23217572250000001 -0.22232314710000003 -0.2123706078 -0.20201536800000003 -0.1913363982 -0.1805259744 -0.16977607830000002 -0.1592354295 -0.1486855593 -0.1381515813 -0.1277442504 -0.11757402720000001 -0.1077288093 -0.09809048430000002 -0.0886483593 -0.0794358864 -0.0704863215 -0.0618248763 -0.053398282500000005 -0.0451963377 -0.0372259089 -0.029494255500000004 -0.022006184400000003 -0.014742468000000002 -0.0076874103 -0.0008291412 0.005844307500000001 0.012335486400000002 0.0185874975 0.0246546882 0.030618285300000003 0.0365597118 0.042532334100000006 0.0483600627 0.0541187289 0.0599605839 0.0660376827 0.07247353320000001 0.0791168652 0.0860045643 0.0932468949 0.1009539252 0.1092386664 0.1181944116 0.12779722440000002 0.1380050199 0.14877571320000002 0.16010626320000002 0.17232265620000004 0.18534984570000002 0.19898927730000002 0.2130424947 0.227368332 0.2423736099 0.2579569911 0.27383781150000003 0.2897356032 0.305427483 0.321293196 0.3372615216 0.3530809314 0.3684997989 0.3833101521 0.3978041328 0.4119901776 0.4257409527 0.4389293205 0.4514516874 0.46348885170000004 0.47508054390000004 0.486191448 0.49678624800000004 0.5068563111000001 0.5166474759 0.5260869522 0.5349960018000001 0.5431955922 0.5506301007000001 0.5584150224000001 0.5660597592000001 0.5725487799 0.5768663571 0.5782147416 0.5786832672000001 0.5790494745 0.5793068889 0.5794493301 0.5791700394 0.5748890535 0.5666261886 0.5557411107000001 0.543593682 0.5312597652000001 0.5161311756 0.49801838400000004 0.4779288774 0.456870339 0.43566955560000004 0.4127794902 0.3883230621 0.3632337909 0.33844500000000005 0.31474972980000004 0.29099824830000004 0.2672813961 0.2443389453 0.2229111585 0.2036266605 0.18546511320000003 0.1682618067 0.1523721573 0.1381515813 0.1258981065 0.11497133610000002 0.10504626480000001 0.09606207060000001 0.08795783339999999 0.08067390840000001 0.0741386826 0.0682058889 0.0627146433 0.057504159900000004 0.052417086300000006 0.047420657100000006 0.0426061053 0.0380655468 0.0338910975 0.0301273929 0.026194073400000004 0.0223035255 0.0189891189 0.0167842233 0.016139215800000002 0.0160013853 0.015894652500000002 0.0158198022 0.0157781097 0.015848937900000002 0.0172787454 0.0200511495 0.0235800027 0.027279157499999998 0.030627801000000003 0.0342923265 0.038295689400000006 0.04222273050000001 0.0456580944 0.0482379282 0.0505716291 0.052764948900000004 0.0545624352 0.0557087337 0.055950550200000004 0.055205480700000004 0.0536671746 0.05155400250000001 0.0490842369 0.0464218029 0.042711170400000005 0.0378694449 0.032268229200000005 0.026279126099999998 0.0202374414 0.013697016300000002 0.0065608299000000005 -0.0009742311 -0.0087111819 -0.0164704014 -0.024457703400000003 -0.0327049704 -0.0410956596 -0.0495132282 -0.0578517282 -0.0662431041 -0.0746914761 -0.0831021777 -0.0913804443 -0.0994416156 -0.10742636700000001 -0.1153281258 -0.12303800100000001 -0.1304468073 -0.1374584067 -0.1442710593 -0.1508880024 -0.15717483899999998 -0.1629972702 -0.1682391456 -0.1732174263 -0.1779534 -0.18225998999999998 -0.1859501196 -0.1888652592 -0.19155594600000003 -0.19408535640000002 -0.196166646 -0.1975133628 -0.19786367790000003 -0.19770357870000002 -0.1973462985 -0.19682313120000003 -0.1961655669 -0.19537772579999999 -0.1937688858 -0.19124271269999998 -0.18809272170000002 -0.1846118394 -0.18107180280000001 -0.1770828606 -0.1725104196 -0.16751026260000001 -0.16223797620000002 -0.15683737500000003 -0.1510876359 -0.1449469683 -0.1385477091 -0.1320224895 -0.1254945231 -0.1187926254 -0.1119071826 -0.10497710430000001 -0.0981411039 -0.09152837910000002 -0.08494341660000002 -0.0783830772 -0.07201530810000001 -0.0660082527 -0.060515829900000005 -0.0552129363 -0.0500765184 -0.0453478041 -0.04126821750000001 -0.0380566197 -0.0351298062 -0.0323634843 -0.0300710835 -0.0285656409 -0.028143222300000003 -0.0283443273 -0.0288012771 -0.029462373 -0.030276210600000002 -0.031208454899999998 -0.0328594779 -0.0353069748 -0.0382179942 -0.0412593885 -0.0441131175 -0.0471179205 -0.05034786300000001 -0.05353022700000001 -0.056392490700000006 -0.0586763568 -0.0607853106 -0.0628303032 -0.0645572556 -0.0657118926 -0.06604543260000001 -0.06564852 -0.0647435475 -0.0634524534 -0.06189707790000001 -0.0601829766 -0.057622959 -0.0540578088 -0.049843825200000004 -0.045336915 -0.0408810168 -0.0361190466 -0.0309175884 -0.0255279744 -0.0202013406 -0.0151811712 -0.010238010300000001 -0.0052947513 -0.0005403348 0.0038364948 0.0076521924 0.011097072 0.0143086698 0.017232932700000002 0.0198155133 0.022002554700000003 0.023811518700000003 0.025365128400000003 0.026788559400000002 0.0282070854 0.0297426447 0.0312862482 0.0327985578 0.0343778697 0.0361227744 0.0381327453 0.040546495800000006 0.0433430325 0.0464255307 0.0496966752 0.0530638596 0.056763897300000005 0.060814544400000003 0.06498506970000001 0.0690443496 0.0727689123 0.0765497844 0.08042757930000001 0.08398998270000001 0.0868246803 0.0885278925 0.0896215113 0.09056886300000001 0.09130932180000001 0.0917819676 0.09191970000000001 0.0910752552 0.0891151191 0.0864214893 0.08337626910000001 0.0803548872 0.07693737750000001 0.07288074630000001 0.0684646767 0.0639687537 0.05966903070000001 0.0553526307 0.0509032071 0.046528633800000004 0.0424367847 0.038831904 0.035408214 0.0320519187 0.0290308311 0.0266133528 0.025063569000000004 0.0239936904 0.023052224700000002 0.022305978 0.021821854500000005 0.021668328 0.0221754069 0.0233976348 0.0251131095 0.0270999288 0.0291391335 0.0315642636 0.0345780918 0.03796901640000001 0.041525239500000005 0.045037121400000005 0.04871175120000001 0.052650368100000004 0.0566307756 0.0604303848 0.0638294517 0.0672604011 0.0708170166 0.07400261790000001 0.0763206228 0.077277294 0.0774720225 0.0776266281 0.0777389526 0.0778068378 0.0778249863 0.0767315637 0.0740447028 0.0703003239 0.06603473970000001 0.0617817123 0.057103127100000005 0.0515645973 0.045461992500000006 0.039091280400000004 0.0327473496 0.0262200699 0.0193343328 0.012320379 0.0054086454 -0.0011713140000000001 -0.0075953925 -0.0139986738 -0.020176521300000003 -0.0259243965 -0.031038153300000003 -0.0357694182 -0.0403089957 -0.0444485214 -0.0479800233 -0.050695725600000005 -0.052974490500000006 -0.0551226843 -0.056921053500000006 -0.05815073700000001 -0.0585928737 -0.05854441230000001 -0.05841442980000001 -0.0582181317 -0.0579711159 -0.0576884898 -0.057145212 -0.05626074240000001 -0.05523618600000001 -0.054272549700000006 -0.0535710366 -0.0530519895 -0.052553151000000006 -0.0521294571 -0.0518358438 -0.051727345200000004 -0.05191236180000001 -0.0523982511 -0.053093093400000006 -0.05390516520000001 -0.054742644900000005 -0.0557489547 -0.0570326913 -0.0584566128 -0.0598835754 -0.061176533400000004 -0.0624986271 -0.0639448173 -0.0652756419 -0.0662515407 -0.06663285540000001 -0.0666214758 -0.06658753320000001 -0.06653191050000001 -0.0664554906 -0.06635905830000001 -0.06577251840000001 -0.0643762611 -0.062427798900000005 -0.06018484050000001 -0.057904702200000005 -0.0554178672 -0.052451323200000004 -0.0491452551 -0.0456402402 -0.04207646340000001 -0.0383836851 -0.0344404575 -0.030334874400000003 -0.0261551277 -0.0219893112 -0.017822219400000002 -0.013589694900000001 -0.0093211677 -0.0050461659 -0.0007940214 0.0034170192000000004 0.0076057911 0.011798290800000001 0.0160204167 0.020298165300000004 0.024609267900000002 0.028933417800000003 0.0333104436 0.037780173900000005 0.0423826335 0.0471278286 0.0519948639 0.056983347000000004 0.0620928855 0.0673232832 0.07271662500000001 0.07828723350000001 0.08397811260000002 0.08973197190000001 0.0954917172 0.10130620230000001 0.1072268316 0.113165217 0.11903267610000001 0.1247405265 0.1303372296 0.13590273690000002 0.1413470907 0.14657974470000001 0.1515103488 0.1562097312 0.1607850171 0.16513741980000002 0.16916785830000003 0.17277705540000002 0.1761330564 0.17940900780000002 0.18239419080000002 0.1848765132 0.1866439809 0.18789750270000002 0.1890391905 0.18997908659999999 0.1906251732 0.19088504010000001 0.1904476122 0.18912296790000002 0.1871308512 0.18469287 0.1820307303 0.17872868430000002 0.17418331890000002 0.1686749058 0.16248832740000002 0.1559085642 0.1486689804 0.14027721210000002 0.130987044 0.1210568715 0.11074538430000001 0.0998764929 0.0881005689 0.0756754191 0.0628633629 0.04992652350000001 0.0367656237 0.023114322000000003 0.009212865300000001 -0.0046945755 -0.0183640257 -0.031855522500000004 -0.045397540800000004 -0.058798589400000004 -0.0718634493 -0.08439670530000001 -0.0964523124 -0.1082444229 -0.11964844980000001 -0.13053666690000001 -0.14078124990000002 -0.1504410588 -0.15970670190000003 -0.16851490470000002 -0.1767995478 -0.18449460990000002 -0.1916689572 -0.19847601810000004 -0.20487204 -0.21081130830000003 -0.21624801030000002 -0.22129368570000002 -0.2261053926 -0.2305665882 -0.2345576886 -0.23795891370000002 -0.2410342506 -0.244122831 -0.24685432740000002 -0.24884987760000002 -0.2497309137 -0.2496607722 -0.24937294680000002 -0.24890030100000002 -0.2482645149 -0.24748756290000004 -0.24584016960000002 -0.24237861300000002 -0.2375750484 -0.23192095680000002 -0.2259081135 -0.2192330952 -0.2109918123 -0.2015472348 -0.1912828356 -0.1805823819 -0.1692343701 -0.15664009590000003 -0.1432247247 -0.12943058940000002 -0.1157002191 -0.1018794987 -0.08744241600000001 -0.0729306792 -0.0589053222 -0.0459270846 -0.033681654000000005 -0.0213457752 -0.009736425 0.0002989107 0.0079125498 0.0135251451 0.01877634 0.023229687600000003 0.026404792200000003 0.0278206695 0.027057157200000004 0.0243115344 0.020111873400000004 0.014988404700000001 0.0094714569 0.0030568941 -0.0055477512 -0.0156725541 -0.026603248500000003 -0.037625372100000005 -0.048692817900000004 -0.0605699811 -0.0729556947 -0.0855203427 -0.0979346034 -0.110122155 -0.1223779842 -0.1346321457 -0.1468034127 -0.1588108527 -0.170599824 -0.1822186899 -0.19372788000000002 -0.20518743150000002 -0.2166573816 -0.22814371440000003 -0.23958521550000003 -0.251013375 -0.2624628222 -0.2739678921 -0.2855854827 -0.2973239325 -0.3090893598 -0.3207857247 -0.332316693 -0.34374936510000004 -0.3552537483 -0.36661402260000003 -0.3776034789 -0.38799531000000004 -0.39789291330000004 -0.4076894736 -0.41704634970000004 -0.42560204310000005 -0.432994761 -0.4395923784 -0.4463261586 -0.4523971752 -0.4569514677 -0.4591346832 -0.45920551140000004 -0.4591780434 -0.4591294839 -0.45906002910000004 -0.4589700714 -0.4578332886 -0.45384110910000003 -0.4477700925 -0.4404855789 -0.4328529084 -0.4248557964 -0.4151295738 -0.4039919865 -0.39183111810000004 -0.3790352484 -0.36554178960000006 -0.3506593329 -0.3346407801 -0.3177786654 -0.3003652287 -0.28237565070000004 -0.2633459184 -0.2435014656 -0.22309705800000001 -0.2023878537 -0.18138454560000003 -0.15974692290000003 -0.1376693217 -0.1153703088 -0.0930682548 -0.0707876847 -0.048262158900000005 -0.025655112 -0.0031495986 0.0190707381 0.040991575499999995 0.0628495308 0.0844949034 0.1057592556 0.1264739535 0.1466400762 0.16651121219999998 0.1859406039 0.20476197180000003 0.22280864400000003 0.24009121530000002 0.25690065030000003 0.2731125582 0.2885812605 0.3031607844 0.3168696708 0.33001006769999996 0.34250565330000005 0.35425970100000004 0.36517518990000003 0.3752845911 0.3848514012 0.39384050040000007 0.4021993071 0.4098752397 0.41691685770000003 0.4235403735 0.4297092939 0.4353727050000001 0.4404793986 0.44509157010000006 0.4494406374 0.4534445889 0.45700375500000007 0.46001856420000004 0.4626094833 0.46518872850000004 0.46750182840000004 0.4692567393 0.47016161370000004 0.47024902080000003 0.4702788432 0.47030091570000004 0.47031514020000004 0.47032141860000004 0.46999376460000003 0.46855022310000005 0.46623251250000003 0.46334376180000003 0.4601872962 0.4567284864 0.45222383250000003 0.4467755547 0.44054581230000006 0.4336967646 0.4260864609000001 0.417020157 0.4066829676 0.3953199465 0.3831761475 0.3701291418 0.3554106102 0.33937577280000003 0.32245656390000005 0.3050852121 0.28725838200000003 0.268174008 0.24836820660000003 0.22847274180000002 0.20911908330000004 0.1903966002 0.17132282100000001 0.1525541328 0.13486964580000002 0.119048274 0.105086682 0.0913736754 0.07867590569999999 0.0679443543 0.0601298064 0.05525482500000001 0.050984139600000006 0.04740476490000001 0.0448168869 0.04352069160000001 0.0438440292 0.04579876980000001 0.04888921410000001 0.052597590300000004 0.0564057342 0.060159825 0.06462347310000001 0.0695288655 0.0745142094 0.07921810439999999 0.0834440562 0.0875358072 0.0914905125 0.09526579290000001 0.0988191711 0.10211690070000001 0.10519272810000001 0.10810875060000001 0.110926575 0.11370800430000001 0.11649679110000001 0.1192566384 0.12196616040000001 0.12460769910000001 0.12716369460000002 0.1296652446 0.1322173161 0.13470424920000001 0.13699233360000002 0.13894776090000002 0.14057308170000002 0.1422015417 0.14368540230000001 0.14483081790000002 0.14544374670000002 0.1454797494 0.14538841830000002 0.1452283191 0.1450110276 0.144748512 0.1443675897 0.1436072166 0.14254911 0.1413080469 0.1399988043 0.13869162180000003 0.1372662288 0.13567455630000003 0.13388197500000001 0.1318536594 0.1295164269 0.1267144947 0.123459831 0.1197809829 0.1157064975 0.11112346170000001 0.1055942514 0.09930506039999999 0.0925055532 0.0854454924 0.0781343937 0.0699638409 0.061332904800000004 0.0527496453 0.0447223185 0.037315081800000004 0.0294079275 0.02175858 0.015334207200000002 0.011102369400000001 0.0094004325 0.0081689832 0.0071868060000000004 0.0064995174 0.006152341500000001 0.006663638700000001 0.009660495600000001 0.0144160893 0.019946280599999998 0.0252671265 0.0299812239 0.0356111829 0.0413730864 0.0461849895 0.048964947300000006 0.049248652500000004 0.049137309000000004 0.0489281598 0.0486261099 0.0482363586 0.047204150400000006 0.04343740470000001 0.0376286094 0.030806735400000004 0.0240010479 0.0177873939 0.0109215711 0.0037167147 -0.0032706540000000004 -0.0094841118 -0.014661045000000001 -0.019692103500000002 -0.0243699039 -0.0283191156 -0.0311640156 -0.032761476 -0.033995377800000004 -0.0349997256 -0.0357774624 -0.036331335000000006 -0.0366733116 -0.0368778501 -0.0370213704 -0.037176858900000005 -0.0374172039 -0.0379336023 -0.039265211700000004 -0.0412794009 -0.043754071500000005 -0.0464673213 -0.0493677459 -0.053066410200000004 -0.05739821190000001 -0.0620772876 -0.06681747960000001 -0.07146271080000001 -0.0764153874 -0.0815369922 -0.08659669589999999 -0.09136376730000001 -0.0956982177 -0.0998941509 -0.10391301360000002 -0.1076520951 -0.11100888090000001 -0.11391107130000001 -0.1164872754 -0.1188303939 -0.12101625810000001 -0.12312060120000001 -0.12517844490000002 -0.12705970860000002 -0.12884620770000002 -0.1306541907 -0.1326002004 -0.1347820425 -0.1371589074 -0.1396971468 -0.1423737072 -0.145165437 -0.14808773790000002 -0.15128913330000002 -0.1546633809 -0.15806519460000001 -0.1613494845 -0.1644437547 -0.1676064006 -0.17071901550000002 -0.1735944246 -0.17604545310000003 -0.1779900894 -0.1798603659 -0.18157083750000003 -0.18293501610000001 -0.18376631550000003 -0.1839791925 -0.184066992 -0.1841306589 -0.18417813930000002 -0.1842173793 -0.1842535782 -0.1842780051 -0.184296546 -0.1843182261 -0.18435197250000002 -0.184493727 -0.18521907840000001 -0.18643522410000002 -0.18794665080000003 -0.1895575509 -0.19118610900000002 -0.1933093854 -0.1957208796 -0.1980794979 -0.20004404850000002 -0.20138958810000002 -0.20261083500000002 -0.2037122037 -0.20457146160000003 -0.20506647420000002 -0.20493874800000003 -0.2033482527 -0.20050060590000002 -0.196791543 -0.1926168975 -0.1881089082 -0.18193469040000002 -0.1743094755 -0.1657914525 -0.1569388104 -0.1480902885 -0.1382938263 -0.1278423504 -0.1173203406 -0.10731247290000001 -0.0981581733 -0.08877431969999999 -0.07958234970000001 -0.07135038630000001 -0.0648466506 -0.0605325069 -0.0567961722 -0.0535235562 -0.0510175917 -0.04958121150000001 -0.049550506200000004 -0.0511968204 -0.0541224567 -0.0578405448 -0.061863822 -0.0659014218 -0.0709366986 -0.07676609490000001 -0.08288037360000002 -0.08876990520000001 -0.09405896670000001 -0.0993469491 -0.1045542933 -0.1093970979 -0.11359126530000001 -0.11695482000000001 -0.1200474225 -0.1228650507 -0.125237403 -0.1269941778 -0.1280432592 -0.12888476100000001 -0.1295984385 -0.13013259300000002 -0.1304359182 -0.1304744715 -0.130367052 -0.1301675166 -0.1299019599 -0.12959667270000003 -0.12926460420000002 -0.1288161891 -0.1282411269 -0.1275536421 -0.1267679592 -0.125880939 -0.12476269710000001 -0.12340724940000002 -0.1218439278 -0.12010216230000001 -0.11818313009999999 -0.1158840585 -0.11322074160000001 -0.1102695993 -0.1071072477 -0.10377842040000002 -0.1000781865 -0.0960305805 -0.09172928790000001 -0.08726819040000001 -0.0827137017 -0.07790719410000001 -0.0728738793 -0.0676994967 -0.0624699819 -0.0572495904 -0.05191932690000001 -0.046504206900000004 -0.0410786883 -0.035717229 -0.0304751574 -0.025243484400000002 -0.020048206500000002 -0.0149611329 -0.0100543671 -0.005379804 -0.0008105022000000001 0.0036313677 0.0078726231 0.0118400814 0.0154824363 0.0189530181 0.022245940800000003 0.0252973413 0.0280433565 0.0304402338 0.032642480700000004 0.034670894400000006 0.0364929057 0.038076043500000004 0.039397646700000004 0.040546692 0.0415672263 0.042477888600000006 0.0432977103 0.04404081780000001 0.0446831766 0.0452551977 0.0458026938 0.046372066200000006 0.0470023587 0.0476528598 0.048321901800000004 0.049028025600000004 0.0497895759 0.0506265651 0.051562439099999996 0.052585720200000005 0.053677867500000004 0.054820340099999997 0.0560005812 0.057266365500000006 0.0586070001 0.0599903082 0.0613838187 0.0627621237 0.06417260550000001 0.0656052579 0.06702623640000001 0.06840179460000001 0.0697050531 0.0709878087 0.0722430963 0.07343785620000001 0.074539323 0.0755228736 0.07645923810000001 0.0773450811 0.078144498 0.0788216823 0.0793524033 0.07984977030000001 0.08031034980000001 0.0806819526 0.08091238950000001 0.08096114520000001 0.0809508447 0.0809291646 0.0808972821 0.0808561782 0.0807992802 0.0806284881 0.08034880500000001 0.0800046702 0.079640523 0.0792949167 0.07892360820000001 0.0785188476 0.07809790050000001 0.0776776401 0.07727248710000001 0.0768618405 0.076447368 0.0760426074 0.0756614889 0.0753146073 0.0749710611 0.0746368344 0.0743346864 0.0740875725 0.0739138374 0.0737649216 0.073630917 0.0735246747 0.0734591439 0.0734485491 0.07352094690000001 0.073668195 0.0738709677 0.07411003740000001 0.0743726511 0.07474719689999999 0.0752462316 0.07584238530000001 0.0765083862 0.0772231428 0.0780652332 0.0790485876 0.0801489753 0.0813421656 0.08261001 0.0840331467 0.0856143225 0.0873146898 0.08909530289999999 0.0909252603 0.0929033487 0.0950110272 0.09717118920000001 0.09930653190000001 0.10135574280000001 0.1035158067 0.1057236453 0.10779012180000001 0.1095260994 0.1107670644 0.1118339019 0.11280872160000001 0.1135923444 0.11408568930000001 0.1141737831 0.113509548 0.11213457840000002 0.11024664390000001 0.1080435141 0.10567910790000001 0.1024420041 0.0982392039 0.0933615738 0.0881000784 0.0827107587 0.0767097855 0.07005321 0.0630093357 0.05584676040000001 0.048805338600000005 0.04151592 0.0340001847 0.026550176400000004 0.0194579388 0.012982063500000002 0.0066368574000000005 0.0004340925 -0.0052726788000000005 -0.0101299041 -0.0138300399 -0.0171515097 -0.0202416597 -0.0227642031 -0.024382951200000003 -0.024791439600000003 -0.024526373400000002 -0.0239600421 -0.0231688656 -0.0222292638 -0.021194505000000002 -0.0195773265 -0.0173787093 -0.0148982508 -0.012435254100000001 -0.010272639600000001 -0.0082008657 -0.006130269 -0.0041590476 -0.002384811 -0.0009019314 0.0003391317 0.0014334372 0.00244269 0.003428595 0.0044475597 0.0054084492 0.0063170514 0.007255377900000001 0.008305047900000001 0.0095493483 0.011076765300000001 0.012860419500000001 0.0148384098 0.016949129400000002 0.0191396043 0.021616629300000002 0.024353717400000002 0.027166931100000003 0.029872136700000003 0.0323041338 0.0348685659 0.0375140286 0.0398515554 0.0414924741 0.0420733242 0.042210271800000004 0.042317985600000003 0.0423949941 0.0424396296 0.0424267785 0.0415458405 0.0396874341 0.037246411800000004 0.0346177242 0.032178762 0.029589608700000002 0.0267207723 0.0237815982 0.0209811375 0.0185189256 0.0161822817 0.013902633900000001 0.011817714600000001 0.010064863799999999 0.0087748488 0.007746957 0.006845810400000001 0.0060897537000000005 0.005497033500000001 0.0050849154 0.0048172986000000004 0.0046264941000000006 0.004457075400000001 0.0042537141 0.0039607875 0.0035302266000000002 0.0029656611000000005 0.0022844547000000002 0.0015037749 0.00063765 -0.0004519467 -0.0017916984000000001 -0.0033055776000000003 -0.0049178511000000005 -0.0065552382 -0.0082921968 -0.010165122 -0.0121323213 -0.0141522984 -0.0161840475 -0.0182386539 -0.0203408388 -0.022496193900000003 -0.0247105071 -0.0269895663 -0.0293400423 -0.031761640800000004 -0.034250437800000005 -0.036802705500000005 -0.0394160895 -0.0421605351 -0.0450193653 -0.0479117457 -0.05075694 -0.053478234000000006 -0.056270650500000005 -0.0591231042 -0.061818696000000006 -0.06414091920000001 -0.0658798398 -0.0673527132 -0.0687319011 -0.06987309840000001 -0.0706319019 -0.0708628293 -0.0703986201 -0.0693137322 -0.0677809197 -0.0659725443 -0.06405390450000001 -0.0615409749 -0.058248444600000004 -0.0544431456 -0.05039210610000001 -0.04635735120000001 -0.0421226685 -0.0375552306 -0.0328133709 -0.0280554228 -0.023437561500000002 -0.0188755191 -0.014296113 -0.009764481600000001 -0.0053458614000000005 -0.0011049003000000001 0.0029705661 0.0069266448 0.010778050800000001 0.0145398915 0.0182265876 0.0218165571 0.025311369600000005 0.028742515200000002 0.0321416802 0.0355401585 0.0389448171 0.0423351531 0.0456950781 0.049008503700000004 0.0522600282 0.055505666700000005 0.058744242 0.061907672700000006 0.0649279755 0.0677379519 0.0704354076 0.0730607598 0.07552640520000001 0.0777449367 0.07962983010000001 0.08133049170000001 0.0829344267 0.08435010779999999 0.0854859096 0.0862513839 0.08681251590000001 0.0873127278 0.0877135644 0.0879767667 0.0880637814 0.0879767667 0.08776055430000002 0.0874501659 0.0870805251 0.08668635930000002 0.08619350490000001 0.0855475164 0.0847794915 0.08392052790000001 0.08300162520000001 0.08196961320000001 0.0807790716 0.0794490318 0.0779987214 0.0764470737 0.0747256149 0.072798048 0.0707067522 0.0684943029 0.06620317740000001 0.0637662753 0.06114788820000001 0.058410702 0.05561720640000001 0.0528296949 0.049996959300000005 0.047084076 0.0441535347 0.0412678251 0.0384893388 0.0357782472 0.0330955065 0.030486046500000002 0.0279945027 0.0256657068 0.0234658143 0.0213539175 0.019351402200000003 0.0174798504 0.015760549800000002 0.014167111500000001 0.012666770100000002 0.0112653135 0.0099688239 0.0087830892 0.0076879008 0.0066633444 0.0057122649 0.004837801500000001 0.0040430934 0.0033098940000000003 0.0026238807 0.0019912338 0.0014184279 0.0009117414 0.0004536144 2.79585e-05 -0.0003577707 -0.0006964119 -0.0009804114 -0.0012257595 -0.0014495256 -0.0016463142000000001 -0.0018112203 -0.0019389465000000002 -0.0020429325 -0.0021368142 -0.0022159809 -0.0022761162 -0.0023125113000000003 -0.0023341914 -0.0023527323000000003 -0.0023673492 -0.0023767668 -0.0023802003 -0.0023734314 -0.0023555772000000003 -0.0023312484000000003 -0.0023047614 -0.0022804326 -0.0022545342 -0.0022237308 -0.0021942027000000004 -0.0021717378000000002 -0.0021627126 -0.0021747789 -0.0022095063 -0.0022630689000000003 -0.0023314446 -0.0024108075 -0.0025377489 -0.0027455247 -0.0030181446 -0.0033397164 -0.0036945441 -0.0041232411 -0.0046711296 -0.005319178200000001 -0.0060480612 -0.006838452900000001 -0.0077325363000000005 -0.0087782823 -0.009951362100000001 -0.0112273488 -0.012582011700000001 -0.014054983200000001 -0.0156919779 -0.0174619962 -0.0193334499 -0.021275241299999997 -0.0233204301 -0.0255098259 -0.0278041887 -0.030164474700000003 -0.0325513458 -0.0349915833 -0.0375215823 -0.0400955301 -0.042667810199999996 -0.045192413699999996 -0.04769563140000001 -0.050217193800000004 -0.0527057946 -0.055109637 -0.057377414700000004 -0.0595494468 -0.0616830237 -0.063714969 -0.0655817139 -0.0672197877 -0.06872032530000001 -0.0701873127 -0.07150822920000001 -0.0725697693 -0.0732586275 -0.07367457150000001 -0.0740391111 -0.0743306643 -0.0745264719 -0.0746038728 -0.07442454600000001 -0.0738900972 -0.07310323710000001 -0.0721677555 -0.07118724600000001 -0.0700783236 -0.0686760822 -0.0670576284 -0.0653018346 -0.06348747510000001 -0.0615815883 -0.059491567800000006 -0.0572671503 -0.054958857300000004 -0.05261721030000001 -0.0502266114 -0.0477361467 -0.0451824075 -0.042602769900000004 -0.040034315699999996 -0.0374656653 -0.0348616008 -0.032255280000000004 -0.029679860700000005 -0.027168893100000004 -0.0247013838 -0.022239858600000002 -0.0198308169 -0.017521641 -0.015359517 -0.0132924519 -0.0112479498 -0.0093176361 -0.0075946077 -0.006171765300000001 -0.004943259000000001 -0.0037300563000000004 -0.0026700858000000003 -0.0019039248000000003 -0.001572543 -0.0016401339 -0.0018747891000000002 -0.002242566 -0.0027123669 -0.0032530941 -0.004065067800000001 -0.0053954019 -0.007074972 -0.0089303373 -0.010787762700000002 -0.012685507200000001 -0.0148132962 -0.017047033200000002 -0.019258011000000002 -0.0213177186 -0.0232670637 -0.0252501552 -0.027139168800000002 -0.028802650500000002 -0.030108852 -0.031137724800000002 -0.0321235317 -0.0329706252 -0.0335780604 -0.0338447943 -0.0338465601 -0.0338387121 -0.033828804000000004 -0.0338200731 -0.0338156586 -0.0339077745 -0.0342262071 -0.0347321088 -0.0353844738 -0.0361418058 -0.0372526902 -0.039096577800000004 -0.041498065800000004 -0.044272137600000004 -0.0472336785 -0.050529936600000006 -0.0545384007 -0.0590421717 -0.063813069 -0.06862271580000001 -0.0735312474 -0.0788185431 -0.0842488686 -0.0895758948 -0.0945533907 -0.09924806430000001 -0.10397354130000001 -0.10847289780000001 -0.1124767512 -0.1157159151 -0.118354707 -0.1209253194 -0.12316661010000002 -0.1247995827 -0.1255449465 -0.12548461500000002 -0.1252002231 -0.12474543150000002 -0.1241596764 -0.12348209970000001 -0.1224937422 -0.12083997240000001 -0.1187330787 -0.11639918160000001 -0.1140643035 -0.1117668015 -0.1092761406 -0.10664804160000001 -0.10394725049999999 -0.10123802280000001 -0.0985347792 -0.0957763053 -0.092978199 -0.0901583145 -0.0873347022 -0.0845052039 -0.0816474528 -0.07877989170000001 -0.07592214060000001 -0.0730938195 -0.0702839412 -0.0674599365 -0.06466094730000001 -0.0619278813 -0.0593018424 -0.0567690966 -0.05426470170000001 -0.0518425146 -0.049560120000000006 -0.047475200700000005 -0.045565193700000006 -0.0437216985 -0.0420041637 -0.0404782182 -0.039209196599999996 -0.0381489318 -0.0371284956 -0.036227349 -0.0355336839 -0.035135692200000006 -0.034998156 -0.0348913251 -0.034809117300000005 -0.0347543775 -0.0347304411 -0.034800190200000004 -0.0350611362 -0.035444511000000005 -0.0358762491 -0.0362819907 -0.0366680142 -0.0371355588 -0.0376011414 -0.0379738233 -0.0381629601 -0.038168159400000005 -0.0381565836 -0.038136080700000005 -0.0381070431 -0.0380695689 -0.0378848466 -0.037281335400000004 -0.0363547809 -0.0352158399 -0.033975365400000006 -0.0325866618 -0.030769457400000002 -0.028593108900000004 -0.026143355700000002 -0.0235060353 -0.0206403381 -0.0173259315 -0.0136399221 -0.009673150500000002 -0.0055168497 -0.0011494377000000001 0.0036108648000000004 0.0086738058 0.0139353012 0.0192914631 0.0247450383 0.0304530849 0.036309949200000004 0.0421964397 0.0479933649 0.053694446400000005 0.059464099799999996 0.0651848994 0.0707246064 0.075950982 0.080867754 0.0856933911 0.0903042873 0.0945584919 0.0983135637 0.1016083503 0.10477011330000001 0.10765817729999999 0.110105478 0.11194514730000002 0.1132242732 0.11439048600000001 0.1153801188 0.11609801460000001 0.1164488202 0.1163939823 0.1160740782 0.11556425250000002 0.114932979 0.11424873149999999 0.11348678880000002 0.1124659602 0.11126089980000001 0.1099617615 0.10865889540000001 0.10739154149999999 0.1060699383 0.10470497490000001 0.10331548650000001 0.1019202102 0.10053238950000001 0.0991405467 0.0977352642 0.0963074187 0.09484808310000001 0.0933532353 0.0918307233 0.0902770155 0.0886875012 0.0870577659 0.08537652810000002 0.08363142720000001 0.08184306420000001 0.0800341983 0.0782273925 0.07641676080000001 0.0745532532 0.07268474250000001 0.0708650856 0.069148728 0.0675318438 0.0659061306 0.0643481064 0.062947827 0.0617950539 0.060882723900000005 0.059995801800000005 0.059206783500000006 0.0586110222 0.0583033806 0.058311326700000006 0.058454062200000004 0.05868910980000001 0.0589880205 0.059322541500000006 0.059744273400000006 0.060428520900000005 0.0612440262 0.0620370666 0.06265382130000001 0.0630310158 0.06337220760000001 0.0636681753 0.0638881155 0.06400112670000001 0.0638667297 0.06316423560000001 0.062008029000000006 0.060546731400000005 0.05892867 0.05711470290000001 0.054624826800000005 0.051591574800000005 0.048202514099999996 0.044645506200000004 0.0409482153 0.0367488486 0.0322116255 0.0275493249 0.022975314300000004 0.0185299128 0.013851131400000001 0.0091855935 0.004836722400000001 0.0011078433000000002 -0.0019729872 -0.0050696118 -0.0078996006 -0.0100885059 -0.0112614876 -0.011276987399999999 -0.0108217053 -0.0100436742 -0.0090209817 -0.007831715400000001 -0.0062996877 -0.0036947403 -0.00033079320000000003 0.0033788583000000003 0.007021017 0.0104071347 0.0140477238 0.0177572772 0.0212694534 0.0243176166 0.026836530300000005 0.0293428872 0.031647844800000005 0.033483786300000005 0.0345829968 0.0348872049 0.0350733987 0.035216919 0.035314136100000004 0.035361616500000005 0.035269893000000004 0.0347689944 0.0340003809 0.0331472052 0.0323923257 0.031843260000000005 0.0313129314 0.030813111900000002 0.030385395900000004 0.030071181600000003 0.0298913643 0.0297722709 0.029681332200000004 0.0295937289 0.0294848379 0.029336805000000004 0.0291626775 0.0289589238 0.028719167400000002 0.028437129900000004 0.0280863243 0.027593371800000002 0.0269884872 0.0263130687 0.025608906900000002 0.0248947389 0.024105818700000003 0.023259804300000003 0.0223860276 0.0215137224 0.0206631954 0.019811589299999998 0.0189541953 0.0180902286 0.0172188063 0.0163416942 0.0154659555 0.014583546000000001 0.0136850481 0.012760651800000002 0.011800154700000001 0.010799829 0.0097713486 0.008727368400000001 0.007680543300000001 0.006631265700000001 0.005543434800000001 0.004445793900000001 0.0033752286 0.0023687226000000004 0.0014409909000000002 0.0005222844000000001 -0.00035865360000000005 -0.0011581686000000002 -0.0018329985 -0.0023680359 -0.0028653048 -0.003311856 -0.0036759051 -0.0039257658 -0.0040502547 -0.0041370732 -0.0042047622 -0.0042584229 -0.0043034508 -0.004342887 -0.0043708455000000005 -0.0043934085 -0.0044181297000000005 -0.004452955200000001 -0.0045136791 -0.004639149 -0.0048144537 -0.005017815 -0.0052270623 -0.0054360153 -0.0056975499 -0.0059792931 -0.0062359227 -0.0064221165 -0.0065114856 -0.0065786841 -0.006634306800000001 -0.006674724 -0.006696306 -0.0066685437000000005 -0.0064583154 -0.006092991 -0.0056248578 -0.0051064974 -0.0045581184 -0.0038464029 -0.0029863602000000005 -0.00202086 -0.0009931644 7.5537e-05 0.0012706892999999999 0.0025765965 0.0039575502 0.0053780382 0.006818244300000001 0.008336439900000001 0.0099143784 0.0115190982 0.0131173434 0.014689592100000001 0.016285286700000002 0.017885592000000002 0.0194579388 0.0209697579 0.0224026065 0.0238094586 0.025175403000000002 0.0264707154 0.027666063900000003 0.0287454582 0.0297685431 0.030729432600000002 0.0316077219 0.0323831043 0.0330455736 0.0336469266 0.034192755 0.0346777614 0.035096354100000005 0.0354471597 0.0357539184 0.036025949700000004 0.0362688453 0.036487902600000004 0.036688615200000003 0.0368752014 0.0370467783 0.0372021687 0.0373399011 0.0374626242 0.037589271300000004 0.0377092476 0.0378060723 0.0378634608 0.0378678753 0.0378310878 0.0377618292 0.0376663779 0.0375509142 0.037406511 0.0371414448 0.0367654275 0.0363101454 0.0358072848 0.0352732284 0.0346259646 0.033870987 0.033036057900000006 0.0321490377 0.031226211 0.0302104836 0.029109801600000002 0.02794869 0.0267517719 0.02553543 0.024261111000000002 0.0229363686 0.021581215200000003 0.020215761300000003 0.0188542314 0.0174704328 0.0160701534 0.0146682063 0.0132791103 0.0119140488 0.0105564429 0.0092079603 0.0078763509 0.0065691684 0.0052933779 0.0040453497 0.0028200807000000002 0.0016132545000000001 0.00042065280000000004 -0.0007587054000000001 -0.0019066716000000002 -0.003036195 -0.0041667975000000005 -0.0053184915000000004 -0.006504422400000001 -0.0076914324 -0.008892765 -0.010134809100000001 -0.011443855499999999 -0.0128421729 -0.014316615900000001 -0.0158721876 -0.0175208562 -0.019274688 -0.0211495752 -0.0231806376 -0.0253603215 -0.0276716556 -0.030097864800000002 -0.0326327688 -0.0353498445 -0.0382292757 -0.0412259364 -0.0442947006 -0.0474050592 -0.050642163000000004 -0.0539808003 -0.0573617187 -0.060725862 -0.0640284966 -0.0673482987 -0.07066888560000001 -0.07394091300000001 -0.0771150366 -0.0801521145 -0.0831101238 -0.0859916151 -0.088776576 -0.0914447979 -0.0939810753 -0.09641984130000002 -0.09876639329999999 -0.10101425670000001 -0.10315676070000002 -0.1051968483 -0.10720574010000002 -0.1091493954 -0.11096522640000002 -0.11259074340000001 -0.11399710500000002 -0.1154348586 -0.11681767620000001 -0.11795700960000001 -0.1186642125 -0.11878507170000001 -0.11856768210000002 -0.1181328048 -0.1175171292 -0.1167573447 -0.11580861960000001 -0.1138956696 -0.1110547917 -0.10758685860000002 -0.1037921544 -0.0998911098 -0.0952723656 -0.08996760810000001 -0.0842611311 -0.0784375227 -0.07271485920000001 -0.0666276561 -0.06029432010000001 -0.0540561411 -0.04825470330000001 -0.043135354800000004 -0.0379583235 -0.0329108823 -0.028524537000000003 -0.0253305972 -0.023741082900000002 -0.022682289600000002 -0.0218047851 -0.0211551669 -0.0207801306 -0.0208037727 -0.0220904523 -0.0245067534 -0.027590526900000002 -0.030879819900000004 -0.0339870393 -0.0374729247 -0.0413618049 -0.0453992085 -0.0493307622 -0.052938291600000006 -0.0564834294 -0.059979124800000005 -0.06329902500000001 -0.0663164829 -0.0689279049 -0.0713361618 -0.0735755886 -0.0755878158 -0.077314572 -0.0787175982 -0.0800115372 -0.0811999206 -0.0821923983 -0.0828989145 -0.08325030870000001 -0.08347897979999999 -0.0836677242 -0.0838072224 -0.0838883511 -0.0838798164 -0.0834817266 -0.08269113870000001 -0.081624105 -0.08039648160000001 -0.07909498890000001 -0.0773834382 -0.0752187636 -0.07271005230000001 -0.0699661953 -0.0670727358 -0.0637682373 -0.060035728499999996 -0.0559863567 -0.051731465399999996 -0.047363464800000005 -0.0426898827 -0.0377133678 -0.0325430073 -0.027287790300000003 -0.022041794700000002 -0.016661500200000002 -0.011157011100000001 -0.0056266236 -0.00016863390000000002 0.0051314148 0.0103996791 0.0156293901 0.0207341217 0.025627840199999998 0.0302366763 0.034697381400000005 0.0390139776 0.043109652600000006 0.04690749600000001 0.050343840900000006 0.053581925700000005 0.05664019320000001 0.059447717100000005 0.061933473 0.0640410534 0.06597048420000001 0.0677505087 0.0693057861 0.0705606813 0.0714549609 0.07221847320000001 0.0729040941 0.073448451 0.0737880732 0.0738664551 0.07379052570000001 0.0736308189 0.0734069547 0.073138455 0.072837288 0.0723701358 0.0717234606 0.0709519041 0.0701102061 0.06924780900000001 0.0682910397 0.0672177276 0.0660518091 0.06481771110000001 0.0635359365 0.062154001800000004 0.060669748800000006 0.0591141771 0.057518678700000006 0.055910133 0.054226638900000006 0.052478104500000004 0.0507181905 0.04900095000000001 0.0473730786 0.04572441000000001 0.044074269900000004 0.042521935500000003 0.041166880200000006 0.040096118699999996 0.0391019733 0.038158839900000005 0.0373783563 0.036871866 0.036745022700000005 0.036913264200000004 0.037275253200000004 0.037783116900000004 0.038389276800000004 0.0390596922 0.040096805400000005 0.041518372500000005 0.043158015900000006 0.0448495542 0.046441717199999996 0.048188583900000005 0.0500730849 0.0518717484 0.053361396900000004 0.0543345489 0.05508177660000001 0.0557500338 0.056281245300000005 0.05661743400000001 0.056686005899999996 0.056034621900000005 0.054646016400000004 0.052755629400000004 0.050598704700000004 0.048388119300000004 0.045619442999999996 0.04220281620000001 0.0384161562 0.034537674600000005 0.0308258649 0.0269025516 0.022763810699999998 0.0187415145 0.015167731500000002 0.01235079 0.0097628139 0.0072798048 0.0052020468 0.0038298240000000003 0.0034529238000000004 0.0038746557000000005 0.004806311400000001 0.0061124148 0.0076578822000000005 0.009327838500000001 0.0117555192 0.0150134202 0.01871748 0.0224836371 0.0259449975 0.029465021700000003 0.033128762400000004 0.036648786600000004 0.0397381518 0.0421259058 0.04425850170000001 0.04628465910000001 0.047971881 0.0490875723 0.04940934030000001 0.049244826600000007 0.04887185040000001 0.048341031300000004 0.04770289080000001 0.0470003967 0.045932185800000004 0.044446755600000006 0.0427179393 0.04092006060000001 0.0392232249 0.037554642 0.0358325946 0.0340765065 0.0323061939 0.030541473 0.028796274 0.0270534294 0.025287138900000002 0.0234721908 0.0215832753 0.019619901900000004 0.017592665400000002 0.015504705000000002 0.013359159900000002 0.0111583845 0.0088645122 0.006484017600000001 0.0040570236 0.0016238493 -0.0007764615 -0.0031877595000000002 -0.0056195604 -0.0080301717 -0.010377999 -0.0126223308 -0.0147984831 -0.0169258797 -0.018981270900000003 -0.0209412108 -0.0227831364 -0.024538341600000003 -0.0262237977 -0.0278238087 -0.029322678600000002 -0.0307053981 -0.032011011000000006 -0.0332536437 -0.0344113218 -0.0354614823 -0.0363828375 -0.0372178647 -0.0379925604 -0.0386929944 -0.039305040299999996 -0.0398146698 -0.0402302214 -0.0405836757 -0.0409035798 -0.041218480800000006 -0.041556533400000005 -0.041886738 -0.0422004618 -0.0425296854 -0.0429066837 -0.043363633500000005 -0.0439538031 -0.0446822937 -0.0455240898 -0.0464544702 -0.047449596600000005 -0.0486072747 -0.049949577 -0.05139802350000001 -0.052874134200000006 -0.054301096800000004 -0.055818409500000006 -0.0574401006 -0.059001264 -0.06033679740000001 -0.0612835605 -0.062017446600000005 -0.0626931594 -0.0632472282 -0.0636162804 -0.06373547190000001 -0.06332904360000001 -0.062341176600000006 -0.06093854280000001 -0.0592874217 -0.0575517384 -0.055375586100000006 -0.0525643344 -0.0493280154 -0.045876955500000004 -0.042419519100000004 -0.03874812660000001 -0.0347471181 -0.030618285300000003 -0.026563517999999998 -0.022782645900000002 -0.0190299285 -0.015215310000000001 -0.0116213184 -0.0085302855 -0.006222875399999999 -0.004337982000000001 -0.0025734573000000005 -0.0011063718000000001 -0.00011418840000000001 0.00022572810000000003 -0.0001843299 -0.0012117312000000002 -0.002684016 -0.004428430200000001 -0.0062736912 -0.008623971 -0.011712943800000002 -0.0152684802 -0.019018647 -0.0226920996 -0.0264395196 -0.030424243500000003 -0.0344894094 -0.0384781554 -0.04223401200000001 -0.04583732310000001 -0.0493870716 -0.052802325000000004 -0.056002347 -0.058906695599999996 -0.0615696201 -0.06407470170000001 -0.0664083045 -0.0685568907 -0.0705068244 -0.0722843964 -0.0739292391 -0.0754531245 -0.0768683151 -0.0781867791 -0.0794447154 -0.0806474214 -0.0817649766 -0.0827678529 -0.0836261298 -0.084441537 -0.08525517839999999 -0.0859632642 -0.08646180839999999 -0.08664692310000001 -0.0865588293 -0.0863165223 -0.0859453119 -0.0854700174 -0.0849157524 -0.08394691680000001 -0.08233474140000001 -0.08024226840000001 -0.0778327362 -0.075269187 -0.07231912380000001 -0.068739651 -0.0646669314 -0.060236735400000005 -0.0555851277 -0.0505404333 -0.044934410699999996 -0.0389081277 -0.032602554 -0.0261588555 -0.019451366100000003 -0.012358049400000001 -0.005032431899999999 0.0023714694000000003 0.0096999318 0.0170619444 0.024566005800000002 0.032041422 0.0393174009 0.0462233466 0.052903368 0.05950284930000001 0.06582274560000001 0.0716645025 0.0768290751 0.0815835897 0.08618163480000002 0.0903459798 0.09379900170000001 0.0962631756 0.09807684840000001 0.09973258020000002 0.10109254050000001 0.1020184083 0.10237205880000001 0.1020668697 0.1012179123 0.09998832690000001 0.0985413519 0.09704022570000001 0.0952841376 0.0930452013 0.0905270724 0.0879336027 0.0854689383 0.08307824130000001 0.08060641560000001 0.078169023 0.0758817234 0.0738603729 0.0720630828 0.0703672281 0.068808321 0.0674223642 0.0662451642 0.0652820184 0.064466415 0.0637303707 0.0630061965 0.0622262034 0.06141717270000001 0.0606342366 0.05981971230000001 0.0589152303 0.0578626173 0.0565810389 0.055047834000000004 0.053306951400000004 0.05140253610000001 0.0493787331 0.0471535308 0.0446375601 0.0419199939 0.03909069180000001 0.0362393172 0.0333252567 0.0302632614 0.0271355391 0.0240248862 0.0210144915 0.0180682542 0.015109656300000001 0.0122185512 0.0094756752 0.006961666500000001 0.0045686151 0.0021784086 -3.74742e-05 -0.0019057887 -0.0032535846 -0.0042126102 -0.0050917824000000006 -0.0058203711 -0.006324801300000001 -0.0065317923 -0.006186382200000001 -0.005120918100000001 -0.0035242425 -0.0015870618000000001 0.0004998195 0.0030139263 0.0063967086 0.0104003658 0.0147716037 0.0192574224 0.023981526 0.0292488093 0.0348252057 0.0404719398 0.0459499419 0.051344559 0.05689240830000001 0.062351477100000004 0.0674749458 0.07201619100000001 0.0761384511 0.08018988300000002 0.0838903131 0.08695309320000001 0.0890915751 0.0905081391 0.0917815752 0.0928255554 0.09354580560000002 0.0938482479 0.09362085210000001 0.09289020330000002 0.09181316340000001 0.0905473791 0.08925079140000002 0.0878658156 0.08617888800000001 0.08429468130000001 0.0823219884 0.0803697984 0.0784666584 0.07652574990000001 0.07454157930000001 0.07251022260000001 0.0704278539 0.0683135046 0.06617826 0.06397895610000001 0.0616719384 0.0592133562 0.05658162750000001 0.053788230000000006 0.0508214898 0.047669046300000004 0.0443189313 0.040716012600000004 0.0368106516 0.0326505249 0.0282846825 0.0237622725 0.0190331658 0.014001028200000001 0.0087595452 0.0034058358 -0.0019627848000000002 -0.007378297200000001 -0.0129579309 -0.0185853393 -0.0241397613 -0.029500632 -0.034695321300000005 -0.03986872290000001 -0.044903901600000004 -0.0496785267 -0.05407016940000001 -0.05812179750000001 -0.06202333260000001 -0.0656772633 -0.0689792112 -0.07182509220000001 -0.0742729815 -0.0765439965 -0.07858202400000001 -0.08032437810000001 -0.08170866720000002 -0.0827764857 -0.0837016668 -0.0844957863 -0.0851662017 -0.0857199762 -0.0861627996 -0.08651752920000001 -0.086825367 -0.08712761310000001 -0.08746596000000001 -0.0878595372 -0.08827989570000001 -0.0887193837 -0.0891712323 -0.08962867260000001 -0.0901452672 -0.09077163569999999 -0.09139074479999999 -0.09188095050000002 -0.0921211974 -0.09211560569999999 -0.09206478990000001 -0.0919779714 -0.0918577008 -0.09170643060000001 -0.0912903885 -0.0902187441 -0.0886517928 -0.08676591840000002 -0.08473750470000001 -0.08247983130000001 -0.0796046184 -0.0762473421 -0.0725608422 -0.0686979585 -0.0646143498 -0.060045048000000004 -0.055134750600000004 -0.050041791 -0.0449246988 -0.039768759 -0.034365116700000004 -0.0288758331 -0.0234760167 -0.018340776 -0.0134370513 -0.0085066434 -0.0037573281 0.0005857551 0.004297957200000001 0.0075287826 0.0108005157 0.013742142300000001 0.015949686600000002 0.0170188785 0.0170351631 0.016926762600000003 0.0167406669 0.0164836449 0.0161626617 0.015392576700000002 0.013467069900000002 0.010732924800000002 0.007577047800000001 0.0043868358 0.0012339999 -0.0023497893000000002 -0.0062190495000000005 -0.0101991627 -0.014115609 -0.0179310123 -0.0218375505 -0.025745364 -0.0295511535 -0.0331512273 -0.036526455900000004 -0.0398067237 -0.042952104000000005 -0.045913939200000004 -0.0486434736 -0.051146200800000007 -0.0535191417 -0.055740518100000004 -0.057782763900000006 -0.05961782250000001 -0.0612861111 -0.0629022105 -0.0643891122 -0.0656604882 -0.0666301086 -0.0673253433 -0.0679675059 -0.06851559060000001 -0.0689141709 -0.069107526 -0.0689874516 -0.0684382878 -0.0675532296 -0.066434301 -0.0651836241 -0.0637023141 -0.0615843351 -0.058956628500000004 -0.055975663800000006 -0.052798204800000005 -0.0494087517 -0.045488087100000005 -0.041146083 -0.0365185098 -0.0317407455 -0.026822109599999998 -0.0215456049 -0.0160192395 -0.0103706415 -0.0047277333 0.0008859411 0.0066395061 0.012432605400000001 0.018147519 0.023666526900000002 0.0289672623 0.034213356 0.0393229926 0.044197974 0.0487399059 0.052935446700000006 0.056951955 0.0607472478 0.06426432900000001 0.0674458101 0.0702882576 0.0729192996 0.0753469803 0.0775702206 0.079587549 0.0814127976 0.0830942316 0.08464391730000001 0.08607087990000001 0.0873841446 0.0886386474 0.08992150110000001 0.091123128 0.0921223746 0.09279789120000001 0.0931393773 0.0934197471 0.093647241 0.0938073402 0.0938853297 0.0936714717 0.0926437761 0.09097234829999999 0.0888768342 0.0865766835 0.0840243177 0.08059150440000001 0.0764555103 0.0718588386 0.0670438944 0.0620408925 0.05640377220000001 0.050332068900000006 0.04407937110000001 0.0378992673 0.0318632724 0.025616558700000003 0.0193569939 0.0133307109 0.007784038800000001 0.0027655371000000002 -0.0021516273000000002 -0.0067869504 -0.0109054827 -0.014272176600000002 -0.0169076331 -0.019444989600000004 -0.0216961884 -0.023398713900000003 -0.024289854300000004 -0.024339983400000004 -0.0242278551 -0.024031262700000004 -0.023763253500000005 -0.023436776700000002 -0.0229257738 -0.0218324493 -0.020312487900000002 -0.0185698395 -0.0168086502 -0.0151288839 -0.0132988284 -0.0113591952 -0.009382185900000001 -0.007439904000000001 -0.0055633491 -0.0036624654000000003 -0.0017724708000000002 5.778090000000001e-05 0.0017792397000000002 0.0033782697 0.004939138800000001 0.0064291797 0.007803462600000001 0.0090166653 0.0100706517 0.011089714500000002 0.0120257847 0.0128123505 0.013383194400000001 0.013728898800000002 0.0140248665 0.014272863299999999 0.0144531711 0.014546366100000001 0.0145095786 0.0142634457 0.013852014300000002 0.0133307109 0.0127550601 0.0121285935 0.011295332100000001 0.010284804 0.0091487079 0.0079384482 0.0066698190000000004 0.0052406001 0.0036722754000000006 0.0020019267 0.0002665377 -0.0015211386 -0.0034282026 -0.005432581800000001 -0.007500922200000001 -0.0095998698 -0.011717260200000001 -0.0139081275 -0.0161451999 -0.018391003200000002 -0.0206081613 -0.022786177500000004 -0.0249952914 -0.0271909656 -0.029314438200000004 -0.0313068492 -0.033163686000000005 -0.035037886500000004 -0.0368349804 -0.0384297921 -0.0396975384 -0.0406011375 -0.041431750200000006 -0.0421607313 -0.04271264190000001 -0.04301204310000001 -0.0429659361 -0.042493192199999995 -0.041684652 -0.04064675400000001 -0.03948593670000001 -0.0381983742 -0.0364002012 -0.0341910873 -0.0317379006 -0.029207313000000002 -0.0266752539 -0.023872635 -0.0209018727 -0.0179215947 -0.0150902325 -0.012461937300000002 -0.0097235739 -0.0070503489 -0.004687218 -0.002879235 -0.0017324460000000001 -0.0007373196 0.00011742570000000002 0.0007559586 0.0011025459 0.00102024 0.0002385792 -0.0010885176 -0.0027548442 -0.0045543906 -0.0064074996 -0.0087571908 -0.0114898644 -0.0144000009 -0.0172821789 -0.0200186784 -0.0228822174 -0.0257808762 -0.028558087200000002 -0.0310571847 -0.033215188500000006 -0.0353610279 -0.0373782582 -0.0390755844 -0.0402616134 -0.0408518811 -0.041301767700000006 -0.0416708199 -0.0419371614 -0.042079112099999996 -0.04201623000000001 -0.041464908 -0.040514907600000004 -0.03931249590000001 -0.0380042343 -0.036667327500000006 -0.035030136600000004 -0.0331047279 -0.030961537200000003 -0.028670804100000002 -0.0262676484 -0.023607176400000002 -0.020698511399999998 -0.0175823649 -0.014299546500000001 -0.010862220600000002 -0.0071510976 -0.0031969809 0.0009411714000000001 0.0052045974 0.0095682816 0.014165541900000002 0.0189384993 0.0237939588 0.0286387254 0.033424533900000004 0.0383203125 0.0432433629 0.048062329200000004 0.0526459536 0.05693272740000001 0.0612033147 0.0653382297 0.0691393104 0.07240859100000001 0.0750740661 0.0777017727 0.08013347550000001 0.08206398540000001 0.0831881133 0.08332192170000001 0.0830741211 0.08260942140000001 0.0819658854 0.08118147780000001 0.08015476319999999 0.0781019226 0.0751649067 0.0716696037 0.0679416075 0.0641905578 0.059905353599999996 0.05513337720000001 0.05006386350000001 0.044885654999999997 0.039720689999999996 0.034287029100000005 0.028664918100000002 0.023022696600000003 0.017528508 0.0122874174 0.0070257258 0.0018386883000000003 -0.0030909348000000003 -0.0075804813000000006 -0.0115378353 -0.015408174600000001 -0.0190640673 -0.0222433902 -0.0246843144 -0.0262391013 -0.0275470686 -0.028675611000000004 -0.0295305525 -0.030017324700000004 -0.0300184038 -0.0293614281 -0.0281799117 -0.0266577921 -0.0249787125 -0.0232494057 -0.0210530448 -0.018436914000000002 -0.0155730807 -0.0126337104 -0.0097465293 -0.0067079799 -0.0035368974000000004 -0.0003218661 0.0028482354 0.0059065029 0.008953881300000001 0.0119785986 0.014932683900000002 0.0177683625 0.0204512994 0.0230517342 0.025565056200000002 0.027963405000000004 0.030218724000000002 0.032315121 0.034325582400000006 0.036239611500000005 0.0380229714 0.0396415233 0.041081729399999996 0.0424736703 0.04378281480000001 0.044930781 0.0458393832 0.046461042900000006 0.0470002005 0.04747490640000001 0.047841408 0.0480560508 0.0480685095 0.047811978000000005 0.0473328576 0.046698444900000004 0.0459758403 0.0451992807 0.044138133 0.0428066217 0.0412947045 0.039692241 0.038065841100000004 0.0362746332 0.0343287216 0.0322911846 0.030225198600000003 0.028179225000000002 0.026068799700000003 0.023909422500000003 0.021751909200000002 0.019647173700000003 0.0176342598 0.0156414564 0.013681124099999999 0.0117958383 0.010028076300000001 0.0084078567 0.006850323 0.0053651871 0.0039951225 0.0027831951 0.0017547147000000001 0.0007783254 -0.00013008060000000002 -0.0009051687 -0.0014817024 -0.0018141633000000002 -0.0020676537 -0.0022824927000000004 -0.0024440634000000004 -0.002537847 -0.0025419672 -0.0023803965 -0.0020796219 -0.0016933041 -0.0012751038000000001 -0.0008663211 -0.00037866600000000005 0.0001811907 0.0007680249 0.0013364162999999999 0.0018509508 0.0023794155 0.0029076840000000002 0.003389355 0.003777831 0.0040373055 0.0042554799 0.0044490312 0.0046001052 0.0046910439 0.0047022273 0.0046091304000000005 0.004431177 0.004197306600000001 0.0039364587 0.0036705096000000004 0.0033381468 0.0029392722000000002 0.0025004709 0.0020482299000000002 0.0016057989000000002 0.0011504187 0.0006769881 0.0001918836 -0.0002980278 -0.000786762 -0.0012774582000000003 -0.0017730594000000001 -0.0022744485000000003 -0.0027826065 -0.0032989068 -0.0038256057000000004 -0.0043606431000000005 -0.004901076 -0.005443863300000001 -0.0059867487 -0.006539444100000001 -0.007097535 -0.0076519962 -0.008193508200000001 -0.008714223 -0.009224146800000001 -0.0097241625 -0.0102095613 -0.0106755363 -0.011116986300000001 -0.011530772100000001 -0.0119249379 -0.012309588 -0.012695121000000002 -0.013089777300000001 -0.0134751141 -0.0138559383 -0.014247651600000001 -0.01466595 -0.0151252542 -0.0156238965 -0.0161598168 -0.016734388500000003 -0.017349083100000003 -0.0180068436 -0.0187295463 -0.0195146406 -0.020349275400000002 -0.021220992 -0.022119195600000002 -0.0230671359 -0.024065499599999998 -0.025102122299999998 -0.0261648396 -0.027242762400000002 -0.0283478589 -0.0294834645 -0.0306455571 -0.0318302127 -0.0330343902 -0.034267311 -0.0355276998 -0.0368083953 -0.0381027267 -0.039406181400000004 -0.040752505800000005 -0.0421267887 -0.0434931255 -0.044815709700000005 -0.046068250500000005 -0.04737347100000001 -0.0486878148 -0.0498912075 -0.0508636728 -0.0515004399 -0.052007224500000004 -0.0524565225 -0.0528098787 -0.053028641700000004 -0.0530596413 -0.052613286300000006 -0.051697228500000005 -0.0504542034 -0.04902704460000001 -0.0475332759 -0.04559109210000001 -0.0431534052 -0.0403894377 -0.037468608300000004 -0.0345409119 -0.0313564878 -0.0279116082 -0.0243735336 -0.0209097207 -0.0176683005 -0.014392937700000002 -0.0111069801 -0.0080188902 -0.0053368362 -0.0032423031000000002 -0.0013126761 0.000508158 0.0020083032 0.0029761578000000004 0.0032173857000000004 0.003016575 0.0025874856 0.0019853478 0.0012656862 0.00046489590000000004 -0.0008033409 -0.0025500114 -0.0045589032000000005 -0.0066139020000000005 -0.008513118 -0.010445295600000001 -0.0124535007 -0.0144217791 -0.0162342747 -0.0177843528 -0.0192237741 -0.0205901109 -0.021808611000000002 -0.0228042279 -0.023509861200000003 -0.0240816861 -0.0245873916 -0.0249981363 -0.025284882600000003 -0.0254219283 -0.025484712300000004 -0.0255265029 -0.0255604455 -0.0255996855 -0.0256571721 -0.025733297700000005 -0.025824825 -0.0259313616 -0.0260525151 -0.0261900513 -0.0263943936 -0.026652396600000003 -0.026915500800000002 -0.0271353429 -0.027265717800000002 -0.027353811600000003 -0.0274313106 -0.027492132600000004 -0.0275304897 -0.027535689000000002 -0.0273529287 -0.0269535636 -0.026399691000000003 -0.0257531139 -0.0250696512 -0.024186751200000002 -0.023053401900000003 -0.021733760700000004 -0.0202920831 -0.0187880139 -0.017105697 -0.0152140347 -0.01317483 -0.011049885899999999 -0.008897670000000002 -0.006635582100000001 -0.0042500844000000005 -0.0018041571 0.0006393177 0.0030204009 0.005408056800000001 0.0078129783 0.0101758149 0.012437118 0.0145398915 0.016552805400000002 0.0184994037 0.020337601500000003 0.022024921500000003 0.023521142700000004 0.024880808700000003 0.026142472800000004 0.027299268000000005 0.0283441311 0.0292703913 0.0300873681 0.0308222352 0.0315006948 0.032148449100000004 0.0327904155 0.033408641700000005 0.033996555 0.0345707343 0.035147856600000006 0.035744697000000006 0.036380090700000006 0.0370374588 0.0376868808 0.038298632400000004 0.0388450494 0.039410694 0.0399915441 0.0405011736 0.040852862100000005 0.040962145500000005 0.0409025988 0.0407592747 0.0405454167 0.040274366400000004 0.039955050900000004 0.039324464100000005 0.0383046165 0.0370156806 0.035577730800000006 0.034107408 0.0324477522 0.0305220492 0.028420452900000004 0.026232626700000004 0.024046566300000002 0.0217773171 0.0193895631 0.0169545249 0.014543815500000001 0.0122273802 0.009954305100000001 0.007694669700000001 0.0054901665 0.0033825861 0.0014131305 -0.0004469436 -0.0022279491000000004 -0.0039228228000000006 -0.0055244034 -0.0070256277 -0.008434049400000001 -0.0097652664 -0.0110292849 -0.012236209199999999 -0.0133961436 -0.0145124235 -0.015583871700000002 -0.0166116654 -0.017597178 -0.0185415867 -0.019458036900000003 -0.0203466267 -0.0211961727 -0.0219950991 -0.022732320599999998 -0.0234242199 -0.0240818823 -0.024697557900000004 -0.025263496800000004 -0.025772145300000004 -0.026233509600000003 -0.0266600484 -0.027053821800000002 -0.0274170861 -0.027752097600000004 -0.028068862500000003 -0.0283690485 -0.028646082900000005 -0.0288930987 -0.0291036213 -0.0293057073 -0.0295054389 -0.0296774082 -0.0297963054 -0.029836820700000002 -0.029796894 -0.0296954586 -0.0295441884 -0.0293550516 -0.029139231600000003 -0.028788229800000002 -0.028248483600000002 -0.0275716917 -0.026809650900000002 -0.026013765600000002 -0.025110951300000003 -0.024050588400000003 -0.022880059200000004 -0.021646942199999998 -0.020398423500000002 -0.0190908486 -0.0176949837 -0.0162538947 -0.0148108437 -0.013408504199999999 -0.0120194082 -0.010620207900000001 -0.0092428839 -0.0079194168 -0.0066816891 -0.005510473200000001 -0.0043815384 -0.0033069510000000002 -0.0022990716 -0.0013701627 -0.0005162022000000001 0.0002806641 0.0010311291 0.0017459838 0.0024362154 0.0030903462000000004 0.0037059237 0.0043025679 0.0048998007 0.0055173402 0.0061493985 0.0067844979 0.007428622500000001 0.0080882469 0.0087695514 0.0094816593 0.010221235200000001 0.010976409 0.0117354087 0.012486658500000001 0.013245069600000001 0.0140173128 0.014782394700000001 0.0155192238 0.0162065124 0.016865842500000002 0.0175136949 0.018125250300000003 0.0186760818 0.019141370100000003 0.019558981800000003 0.0199597203 0.0203119974 0.0205846173 0.0207460899 0.020836930500000003 0.0209147238 0.020975251500000004 0.0210144915 0.0210285198 0.0209907513 0.0208959867 0.0207714978 0.020644948800000004 0.0205437096 0.020458362600000002 0.020369189700000002 0.020289140100000002 0.0202313592 0.020208894300000002 0.0202505868 0.020365658100000003 0.020536254 0.020744520300000003 0.0209726028 0.021274750800000002 0.021698640900000003 0.0222094476 0.0227725416 0.0233529012 0.0239845671 0.0247040325 0.025472547900000003 0.0262510695 0.0270006516 0.027762888600000004 0.0285685839 0.029349656100000003 0.030037729500000002 0.030564624600000003 0.030984492600000003 0.0313845444 0.0317232837 0.031959410400000006 0.032051722500000004 0.0319260564 0.0315687762 0.0310394286 0.030397658400000003 0.0297031104 0.0288229572 0.027617994899999998 0.026188481700000002 0.0246349701 0.0230581107 0.0213871734 0.0195221943 0.017568238500000003 0.0156306654 0.013814834400000002 0.012014503200000002 0.0101297079 0.0083457594 0.0068490477 0.0058255704000000005 0.005153193 0.0045481122 0.0040551597 0.0037198539000000003 0.0035880075000000004 0.0039003579000000004 0.0048065076 0.006126345 0.0076788756 0.0092831049 0.0110930499 0.013361710500000002 0.0159160383 0.0185817096 0.0211840083 0.023783952599999998 0.026533793700000002 0.029290698 0.031910752800000004 0.0342500454 0.0364057929 0.0385453539 0.040510100699999996 0.042140032200000004 0.0432750492 0.044041308300000005 0.0447323247 0.0452978712 0.04568536620000001 0.0458423262 0.0456941952 0.0452460744 0.0445895892 0.0438169536 0.0430200873 0.0421433676 0.0410585778 0.039835467000000006 0.038545157700000006 0.0372588705 0.035975526300000005 0.0346330278 0.0332524665 0.0318558168 0.030464758800000002 0.029078213400000004 0.0276774435 0.0262719648 0.024871685400000003 0.0234866115 0.022110268500000002 0.020731473 0.019365430500000003 0.0180276408 0.0167333094 0.015472135800000002 0.0142245 0.013012572600000001 0.0118589166 0.0107859969 0.009779785200000002 0.0088068294 0.0078899868 0.007052997600000001 0.0063193077 0.0056701799999999995 0.005060292300000001 0.0045080874 0.0040327929 0.0036536364 0.0033510960000000005 0.0030775932000000005 0.0028420551 0.0026542917 0.0025242111 0.0024435729 0.0023828490000000003 0.002333799 0.002288673 0.002239623 0.0021885129 0.002143485 0.0020972799 0.0020422458 0.0019709271 0.0018644886 0.0017065476 0.0015053445 0.0012699045 0.0010089585 0.0007035732 0.0003190212 -0.00012968820000000002 -0.0006269571000000001 -0.0011568933 -0.0017333289 -0.0023900103000000002 -0.0031087890000000003 -0.0038706336000000003 -0.0046565127000000005 -0.0054732933 -0.0063479529 -0.0072621468 -0.0081971379 -0.0091338948 -0.010072908 -0.0110339937 -0.0120050856 -0.0129732345 -0.013925687400000001 -0.014859108900000001 -0.0157845843 -0.016701034500000003 -0.017606889900000002 -0.0185009733 -0.0193788702 -0.0202395996 -0.0210910095 -0.0219414384 -0.022799126700000002 -0.0236626029 -0.024522057000000003 -0.0253861218 -0.026263822500000002 -0.0271641843 -0.0280897578 -0.0290333817 -0.0299977047 -0.0309854736 -0.0319994352 -0.0330437097 -0.0341198667 -0.0352235898 -0.0363506607 -0.0374968611 -0.0386668017 -0.039869998200000006 -0.0410946786 -0.042328482300000005 -0.04355924490000001 -0.044795403 -0.046057851899999995 -0.047319123600000006 -0.0485503767 -0.0497224755 -0.0508617108 -0.0520265502 -0.0531433206 -0.0541350135 -0.0549244242 -0.055539020700000004 -0.0561297789 -0.056642939999999996 -0.057017780100000005 -0.0571934772 -0.0570890007 -0.056671389 -0.056011175999999996 -0.055181053800000004 -0.054253812600000006 -0.0531122229 -0.05145246900000001 -0.0494000208 -0.0470949651 -0.0446773887 -0.042116292 -0.039172114800000005 -0.0359680707 -0.0326406168 -0.0293265045 -0.026009743499999998 -0.022502374199999998 -0.0189622395 -0.015560327700000001 -0.012467627100000002 -0.009614781000000001 -0.0066869865 -0.00395343 -0.0017055666 -0.00023504760000000002 0.0004994271 0.0011149065 0.00160884 0.0019495413 0.0021054222 0.0018274068000000002 0.0007255476000000001 -0.0009555921 -0.002946924 -0.0049793598 -0.0070304346000000005 -0.0094743018 -0.012165479100000001 -0.0149332725 -0.017607086100000002 -0.0201474837 -0.022741836300000002 -0.0253067589 -0.0277445439 -0.029957876100000003 -0.0319333158 -0.033811244100000006 -0.0355601709 -0.0371398752 -0.0385097436 -0.0396774279 -0.0407402433 -0.0416961297 -0.0425373372 -0.0432561159 -0.0438824844 -0.0444860937 -0.0450257418 -0.045455125500000006 -0.0457277454 -0.045853803900000004 -0.0459561222 -0.0460372509 -0.046093069800000004 -0.0461189682 -0.046022241600000006 -0.0456062976 -0.044940394800000005 -0.044107722 -0.0431911737 -0.0421503327 -0.0407356326 -0.0390150567 -0.0370752273 -0.035002962900000004 -0.0327823713 -0.030219705 -0.027388833300000002 -0.0243804006 -0.021284757 -0.0181099467 -0.0147143133 -0.0111712356 -0.007568120700000001 -0.0039921795 -0.0004627377 0.0031325292000000003 0.0067305429 0.010256355 0.0136351152 0.0168524028 0.020015735399999998 0.0230764554 0.0259751142 0.0286519689 0.0311060385 0.0334551411 0.0356607234 0.0376732449 0.0394432632 0.0409840218 0.042433253100000005 0.04375152090000001 0.0448865379 0.0457861149 0.04647359970000001 0.047122335 0.047687292900000004 0.048106866600000006 0.0483196455 0.0483231771 0.048270693600000004 0.0481814226 0.0480622311 0.0479202804 0.0477186849 0.0473455125 0.04684039560000001 0.0462537576 0.04563612 0.0450041598 0.044284007699999996 0.0434841984 0.042620526 0.0417092751 0.0407505438 0.0397081332 0.038591657099999996 0.0374146533 0.0361907577 0.034917714 0.0335617758 0.0321407973 0.0306773415 0.0291938733 0.0276932376 0.026135802 0.024547857300000003 0.022961187900000003 0.0214078725 0.019895857200000002 0.0183768768 0.0168786936 0.015436035 0.014083628400000001 0.012829812300000002 0.0116143533 0.010458539100000002 0.0093912111 0.008441505 0.007613541000000001 0.0068413959 0.0061343892 0.005509197900000001 0.0049827933 0.004553802 0.0041689557 0.0038286468000000005 0.0035389575000000003 0.0033057738000000004 0.003122523 0.0029515347000000003 0.002801736 0.0026865666000000002 0.0026191719 0.0026002386 0.0025881723000000002 0.0025788528000000002 0.0025725744000000004 0.0025696314000000003 0.0025863084 0.0026755794 0.0028220427 0.0030040182000000003 0.0031993353000000003 0.003405051 0.003670902 0.0039790341 0.0043038432 0.0046199214 0.0049255029 0.0052766028 0.0056292723 0.005929164 0.0061218324 0.0061868727 0.0062307234 0.0062652546 0.0062889948 0.0063008649000000005 0.0062632926 0.0060564977999999995 0.0057315906 0.005357731500000001 0.0050037866999999995 0.0046992843 0.0043453395 0.0039884517 0.0036932688000000003 0.0035246349000000003 0.0035313057 0.0036729621 0.0039197817000000005 0.0042473376 0.0046311048 0.0051140511 0.005929556400000001 0.007007283 0.0082403019 0.0095219784 0.0108095409 0.012281040900000002 0.0138694761 0.015474294000000001 0.0169949421 0.018394044300000002 0.019845630000000003 0.0212598396 0.022511988 0.0234770958 0.0241073883 0.0246642039 0.025144501500000003 0.025503645600000003 0.025697098800000002 0.025668159300000003 0.025366403699999998 0.0248588343 0.0242237349 0.0235393893 0.0228351294 0.0219521313 0.020925711000000003 0.019820712600000002 0.018701784 0.017612187300000002 0.0164897271 0.015333520500000001 0.0141544566 0.012963816900000001 0.011771705700000001 0.0105759648 0.0093664899 0.0081330786 0.0068656266 0.0055560897 0.0042092748 0.0028260648000000004 0.0014063616000000003 -5.0031e-05 -0.0015485085 -0.0031077099 -0.0047114487 -0.0063389277 -0.007969447800000001 -0.0095945724 -0.0112543263 -0.0129257541 -0.014576286600000002 -0.0161729622 -0.0176998887 -0.019213081200000003 -0.0206901729 -0.022095847800000002 -0.0233945937 -0.0245723823 -0.025708478400000002 -0.0267805152 -0.027747977400000002 -0.028570644 -0.0292429233 -0.029903626800000003 -0.0305089038 -0.0309843945 -0.0312555429 -0.031289583600000004 -0.0312780078 -0.031255444800000004 -0.031222875600000005 -0.031180692600000004 -0.031093776 -0.0307821123 -0.030280821300000003 -0.029660633100000004 -0.028992375900000002 -0.0283177422 -0.0275205816 -0.0266056029 -0.0256039038 -0.024546483900000002 -0.0234494316 -0.0222514344 -0.0209642643 -0.0196145064 -0.0182287458 -0.0168208146 -0.0153410742 -0.0138086541 -0.0122560254 -0.0107158554 -0.009204723 -0.0076613157 -0.0061162407 -0.0046184499 -0.0032168952 -0.0019306080000000003 -0.0006350994 0.0006118497 0.0017173386 0.0025879761 0.0031749084 0.0036903258 0.0041412915 0.0044855244 0.0046805472 0.0046709334000000005 0.0043698645 0.0038338461 0.0031404753000000003 0.0023677416000000002 0.0015482142 0.0004579308 -0.0008664192 -0.0023294826 -0.0038361024000000002 -0.0053231022 -0.0069255657000000005 -0.0086124933 -0.0103114872 -0.0119502477 -0.0134831583 -0.015026565600000001 -0.0165422106 -0.0179543601 -0.0191876733 -0.0202082076 -0.021225995100000002 -0.022179723300000002 -0.022945884300000004 -0.0234006759 -0.0234699345 -0.023439817800000002 -0.0233804673 -0.0232946298 -0.0231848559 -0.0230104341 -0.0224841276 -0.021648708000000003 -0.0206204238 -0.0195157197 -0.018416607300000002 -0.0171522945 -0.0157226832 -0.0141802569 -0.0125770086 -0.0109490391 -0.0092148273 -0.0073880091000000005 -0.0055093941 -0.0036194976 -0.0017463762 0.00017206740000000003 0.0021163113 0.0040444668 0.0059143509 0.0076985937 0.0094707702 0.0112080231 0.012860713800000001 0.0143793018 0.0157348476 0.0170473275 0.0182895678 0.0193939776 0.020292769800000002 0.020946704400000002 0.0215377569 0.0220673988 0.022481577 0.022725944100000003 0.022758120899999998 0.022652859600000002 0.022456169100000003 0.0221949288 0.021895723800000003 0.0215679717 0.0210936582 0.0204923052 0.0198229689 0.0191443131 0.018503131500000002 0.0178371306 0.017148762900000003 0.0164657907 0.0158158782 0.015221392200000001 0.0146529027 0.0141069762 0.0135913626 0.0131141061 0.012682368000000001 0.0122924205 0.011931903 0.0115888473 0.0112513833 0.010910583900000001 0.010585774800000001 0.0102707757 0.0099508716 0.0096114456 0.0092391561 0.0088370442 0.0084093282 0.007957970100000001 0.0074849319 0.0069897231 0.006452037 0.0058813893 0.0052953398999999995 0.004711743 0.0041431554 0.0035568117000000002 0.0029641896 0.0023917761000000004 0.0018661563 0.0014054787000000002 0.0009484308 0.0005092371000000001 0.00012851100000000002 -0.0001532322 -0.00030567960000000004 -0.000415944 -0.0005085504 -0.0005778090000000001 -0.0006179319 -0.0006178338 -0.0005207148 -0.0003390336 -0.0001055556 0.0001467576 0.0003913209 0.0006721812000000001 0.0009919872 0.0013334733 0.0016789815000000001 0.0020134044 0.0023483178 0.0026883324000000004 0.003032271 0.0033785640000000006 0.0037253475 0.0040668336 0.0044081235000000005 0.0047574576 0.0051229782 0.0055117485 0.0059189616000000006 0.006345108 0.0067941117 0.0072698967 0.007777368 0.008329671 0.0089218026 0.009543364200000001 0.010183957200000001 0.010836518400000002 0.0115297911 0.012253769100000002 0.012983829300000001 0.0136950543 0.014368314600000001 0.015054524100000001 0.015738575400000003 0.0163785798 0.0169325505 0.0173677221 0.0177780744 0.0181630188 0.018476742600000002 0.0186736293 0.018712967400000002 0.018643708800000002 0.018503131500000002 0.018307912500000002 0.018074728800000002 0.017810447400000002 0.017389500300000003 0.0168107103 0.0161277381 0.015394048200000001 0.014655943800000001 0.0138436758 0.0129471399 0.0119943927 0.011013196500000001 0.010028174400000001 0.009007542 0.007948846800000001 0.0068687658 0.005783976000000001 0.0047089962 0.0036261684000000005 0.0025350021 0.0014464845000000002 0.0003713085 -0.0006809121 -0.0017252847000000001 -0.0027606321000000003 -0.0037764576 -0.0047620683 -0.0057090275999999995 -0.006637544100000001 -0.0075453615 -0.008418059100000002 -0.009241118100000001 -0.0100027665 -0.0107363583 -0.011440422 -0.0120942585 -0.012677266800000002 -0.013173064200000001 -0.0136382544 -0.0140746032 -0.0144522882 -0.014741781300000001 -0.014917968900000002 -0.015049815300000002 -0.015163415100000001 -0.015250822200000002 -0.0153039924 -0.0153142929 -0.015266518200000002 -0.0151715574 -0.015048638100000001 -0.0149168898 -0.014793676200000001 -0.014658003900000001 -0.014506831800000002 -0.0143516376 -0.014203899 -0.0140747013 -0.013961395800000002 -0.0138565269 -0.013754993400000002 -0.0136516941 -0.0135424107 -0.0134371494 -0.0133335558 -0.013222114200000001 -0.013093210800000001 -0.0129371337 -0.0127383831 -0.0124964685 -0.0122160006 -0.011901393900000001 -0.0115554933 -0.0111394512 -0.0106508151 -0.0101085183 -0.009531690300000001 -0.0089370081 -0.0082866051 -0.0075799908 -0.006842769300000001 -0.006100740900000001 -0.0053772534 -0.0046385604 -0.0038853486 -0.0031455765000000004 -0.0024468102 -0.0018143595000000002 -0.0012018231 -0.0006071409000000001 -6.2784e-05 0.00039897270000000006 0.0007491897000000001 0.0010603629000000001 0.0013493655000000001 0.0015855903 0.0017380377000000002 0.0017776701000000001 0.0017405883 0.0016593615 0.0015436035000000001 0.0014031243 0.0012449871 0.000994734 0.0006392196000000001 0.00021022830000000001 -0.0002605536 -0.0007434999000000001 -0.0012813822 -0.0018895041 -0.0025500114 -0.0032450499000000006 -0.0039582369 -0.0047191005 -0.0055310742000000005 -0.0063736551 -0.0072264384 -0.0080703927 -0.008937302400000001 -0.009825990300000002 -0.0107067321 -0.0115499997 -0.0123284232 -0.013097036700000002 -0.0138558402 -0.0145573533 -0.015154389900000002 -0.015602903100000001 -0.0159931449 -0.016356213 -0.0166539465 -0.0168481845 -0.016901649 -0.0168255234 -0.016655614200000002 -0.0164161521 -0.016131564 -0.0158230395 -0.015390320400000001 -0.0148085874 -0.014125713300000002 -0.0133897671 -0.012646757700000002 -0.011849499000000001 -0.0109751337 -0.010047402 -0.0090895536 -0.008124347700000001 -0.0071307909000000004 -0.0061001523 -0.005046264000000001 -0.0039825657 -0.0029221047000000003 -0.0018515394000000003 -0.0007673382000000001 0.000318825 0.0013955706000000003 0.0024517152 0.0035035434 0.0045523305 0.0055826748 0.0065791746 0.0075269187 0.008453277 0.0093612906 0.0102273174 0.011027322899999999 0.011738744100000002 0.0124162227 0.013069372500000002 0.013656599100000002 0.014136406200000002 0.014468965200000001 0.0147302055 0.014965743600000001 0.015155174700000001 0.0152781921 0.015314391 0.0152392464 0.0150668847 0.014826343500000002 0.0145471509 0.0142572654 0.013895374500000002 0.0134378361 0.01291977 0.0123759036 0.01184067 0.011287091700000002 0.010700159400000001 0.010100179800000001 0.0095076558 0.008942501700000001 0.0083899044 0.0078412311 0.0073086462 0.006804412200000001 0.006340399200000001 0.005906110500000001 0.0054925209 0.005103750600000001 0.0047436255 0.0044159715 0.0041167665 0.0038395359 0.0035808462000000004 0.0033377544 0.0031069251 0.0028906146 0.0026882343 0.0024948792 0.0023055462000000004 0.0021155265 0.0019261935 0.001740294 0.0015565527000000001 0.0013740867 0.0011920131 0.0010077813 0.0008226666 0.0006399063 0.00046283580000000004 0.0002946924 0.0001301787 -3.20787e-05 -0.0001866843 -0.00032834070000000007 -0.0004516524 -0.0005668218000000001 -0.0006780672 -0.0007770501 -0.0008558244000000001 -0.0009063459000000001 -0.0009410733000000001 -0.0009715824 -0.000995715 -0.001011411 -0.0010165122 -0.0010020915 -0.0009667755 -0.0009167445 -0.0008584730999999999 -0.0007981416 -0.0007261362 -0.0006358842 -0.0005327811 -0.0004221243 -0.0003094074 -0.0001894311 -5.84676e-05 7.88724e-05 0.00021817440000000002 0.0003549258 0.0004940316 0.0006374538000000001 0.0007794045000000001 0.0009137034000000001 0.0010346607000000002 0.0011527731000000002 0.0012717684 0.0013796784000000002 0.0014646330000000001 0.0015148602 0.0015440940000000002 0.0015692076000000002 0.0015888276000000001 0.0016013843999999999 0.0016057008000000001 0.0015800967 0.001515645 0.0014244120000000001 0.0013183659 0.0012096711 0.0010844955000000002 0.0009301842000000001 0.0007555662000000001 0.0005694705 0.0003808242 0.00018236790000000002 -3.21768e-05 -0.0002555505 -0.00048069000000000003 -0.0007002378 -0.0009201780000000001 -0.0011448270000000002 -0.0013660425 -0.0015758784 -0.0017660943 -0.0019475793000000002 -0.0021266118 -0.0022915179 -0.0024303294 -0.0025311762000000005 -0.0026089694999999998 -0.0026806806 -0.0027399330000000004 -0.0027800559000000003 -0.0027946728 -0.0027792711000000003 -0.0027384615 -0.0026797977 -0.0026106372000000004 -0.0025383375 -0.0024508323 -0.0023381154 -0.0022099968000000004 -0.0020763846 -0.0019473831 -0.0018189702000000001 -0.0016843770000000001 -0.0015493914000000001 -0.0014196051 -0.0013007079 -0.0011894625 -0.0010813563 -0.0009797247000000002 -0.0008880993 -0.0008100117 -0.0007412436 -0.00067689 -0.0006195996 -0.0005721192 -0.0005373918000000001 -0.0005105124000000001 -0.0004856931 -0.00046519020000000005 -0.00045126000000000004 -0.00044596260000000004 -0.00044890560000000003 -0.0004572441000000001 -0.0004698009 -0.0004853988 -0.0005027625 -0.0005274837 -0.000564075 -0.0006092010000000001 -0.0006594282 -0.0007114212 -0.0007685154 -0.0008345367 -0.0009057573000000001 -0.0009781551000000001 -0.0010478061000000001 -0.0011202039 -0.0011986839 -0.001274319 -0.0013379859 -0.0013808556 -0.0014084217000000002 -0.0014330448000000001 -0.0014530572000000003 -0.001466595 -0.0014717943000000001 -0.0014508009 -0.0013906656000000001 -0.0013021794000000002 -0.0011960352 -0.0010830240000000001 -0.0009483327 -0.0007716546 -0.0005644674000000001 -0.0003380526 -0.00010369170000000002 0.0001472481 0.0004282065 0.0007277058 0.0010343664 0.0013365144000000002 0.0016417035000000002 0.0019602342 0.0022773915000000003 0.0025786566 0.0028492164 0.0031059441000000003 0.0033670863 0.0036058617000000004 0.0037957833 0.003909971700000001 0.0039676545 0.0040167045 0.0040552578 0.0040806657000000005 0.0040904757 0.0040503528 0.0039325347 0.0037628217 0.0035672103 0.0033715989000000003 0.0031660794 0.0029220066 0.0026564499 0.0023866749000000004 0.0021298491 0.0018821466000000001 0.0016283619000000001 0.0013802670000000001 0.0011499282000000002 0.0009491175 0.0007721451 0.0006033150000000001 0.00045018090000000004 0.0003205908 0.00022249080000000002 0.0001464633 7.52427e-05 1.5401700000000002e-05 -2.65851e-05 -4.4145000000000005e-05 -4.2673500000000004e-05 -3.69837e-05 -2.77623e-05 -1.52055e-05 9.810000000000001e-08 3.4629300000000004e-05 0.00010849860000000002 0.0002141523 0.00034413480000000006 0.0004908924000000001 0.0006771842999999999 0.000938817 0.0012635279999999999 0.0016386624 0.0020514672 0.0025314705000000002 0.0031234059 0.0038032389000000003 0.0045458559 0.0053264376 0.0061681356 0.007114113900000001 0.0081290565 0.0091764702 0.0102197637 0.0112739463 0.012379533300000002 0.0134929683 0.014569812000000001 0.0155653308 0.0165018915 0.017436882600000002 0.0183171339 0.0190879056 0.0196946541 0.0201764232 0.0206380818 0.021034602000000003 0.021318895799999998 0.021443777100000002 0.0214155243 0.021313304100000003 0.0211548726 0.020956514400000004 0.020734808400000002 0.0204449229 0.0200145582 0.019485308700000002 0.018900436500000003 0.0183033018 0.0176941008 0.0170247645 0.016308634500000002 0.015560425800000001 0.014794853400000002 0.014010445800000002 0.0131898393 0.012340980000000001 0.0114723045 0.0105920532 0.0096970869 0.008776222200000001 0.0078400539 0.006899176800000001 0.00596448 0.0050338053 0.0040943016 0.0031576428 0.0022356990000000003 0.0013404384 0.00047215530000000003 -0.0003822957 -0.0012173229000000002 -0.0020264517 -0.0028035999000000002 -0.0035468055 -0.0042630336000000005 -0.004955521500000001 -0.0056270159999999994 -0.0062805582 -0.006915069 -0.0075277035 -0.008124347700000001 -0.00871128 -0.0092946807 -0.009876609900000001 -0.0104522607 -0.011021829300000001 -0.01158561 -0.0121439952 -0.012700810800000002 -0.0132586074 -0.0138100275 -0.0143475174 -0.014863523400000002 -0.0153615771 -0.015854431500000002 -0.0163305108 -0.0167772582 -0.0171824112 -0.0175535235 -0.0179156106 -0.0182511126 -0.018541096200000003 -0.01876653 -0.018938008800000003 -0.0190997757 -0.019238685300000002 -0.0193391397 -0.0193859334 -0.019369746900000002 -0.0193022541 -0.019194932700000004 -0.0190587699 -0.018904851 -0.0187104168 -0.018419256000000002 -0.0180524601 -0.0176333769 -0.0171855504 -0.0167016231 -0.0161343108 -0.015500094300000001 -0.014817416400000002 -0.0141052104 -0.013358277 -0.0125427717 -0.0116783145 -0.010786095 -0.009887793300000001 -0.0089808588 -0.008034880500000001 -0.007074481500000001 -0.0061266393 -0.0052181352 -0.0043434756000000005 -0.0034607718000000003 -0.0026057322 -0.0018170082 -0.0011332512000000001 -0.0005284647 9.133110000000002e-05 0.0006534441 0.0010789038 0.0012881511 0.0012917808000000002 0.0012679425 0.0012266424000000001 0.0011695482000000001 0.0010980333 0.0009297918000000001 0.0005024682 -0.00011203020000000001 -0.0008316918 -0.0015742107 -0.0023292864 -0.0032123826000000004 -0.004187104200000001 -0.0052094043000000005 -0.0062350398 -0.0072576342 -0.0083328102 -0.009429372000000002 -0.010511415 -0.011543132700000002 -0.012521189700000001 -0.013495322700000001 -0.014436984600000001 -0.0153133119 -0.016091441100000003 -0.0167798088 -0.0174488508 -0.018062956800000002 -0.0185807286 -0.0189606699 -0.019211413500000003 -0.0194361606 -0.0196250031 -0.019760871600000004 -0.0198265986 -0.0197984439 -0.019662869700000002 -0.019445872500000003 -0.019174920300000002 -0.0188775792 -0.018541881 -0.0180878742 -0.0175388085 -0.0169244082 -0.0162742995 -0.0155901501 -0.0148182012 -0.0139742469 -0.013078692000000001 -0.012151745100000002 -0.0111940929 -0.0101704194 -0.0090983826 -0.0079991721 -0.0068940756 -0.0057863304 -0.0046457217 -0.0034911828 -0.0023448843 -0.0012290949 -0.0001488177 0.0009264564 0.0019809333000000004 0.0029953854 0.0039508794 0.004843687500000001 0.005704416900000001 0.0065245329 0.007292459700000001 0.0079965234 0.0086361354 0.0092367036 0.0097964622 0.010311291 0.0107773641 0.0111970359 0.0115870815 0.011946618 0.012273781499999999 0.0125662176 0.0128283408 0.013075454700000001 0.0133019676 0.013500620100000001 0.013664447100000001 0.013797666900000002 0.0139273551 0.0140425245 0.0141295392 0.0141745671 0.0141761367 0.0141675039 0.014152690800000001 0.0141327765 0.0141090363 0.0140742108 0.0140066199 0.0139160736 0.0138149325 0.013715557200000002 0.013625109 0.0135330912 0.0134386209 0.013341600000000002 0.013242224700000001 0.013142457000000001 0.0130456323 0.012946355100000001 0.0128381508 0.0127149372 0.012570534000000001 0.0124019001 0.012208643100000001 0.011990664900000001 0.011747671200000002 0.011471519700000002 0.0111388626 0.010758725100000002 0.0103430754 0.0099035874 0.009439770600000001 0.0089217045 0.0083637117 0.007784627400000001 0.0072029925 0.0066252815999999996 0.0060242229 0.0054138447 0.0048122955 0.0042376257 0.0036972909 0.0031659813000000005 0.0026521335 0.0021679119 0.0017252847000000001 0.0013283721000000002 0.0009547092 0.0006065523 0.0002891007 7.3575e-06 -0.0002388735 -0.00046597500000000004 -0.000672966 -0.0008570016000000001 -0.0010151388000000001 -0.0011506149 -0.0012823632 -0.0014018490000000002 -0.0014977908000000002 -0.0015590052 -0.001583334 -0.001600992 -0.0016149222 -0.0016246341000000003 -0.0016294410000000001 -0.0016193366999999999 -0.0015609672000000002 -0.0014644368000000002 -0.0013445586 -0.0012163419000000002 -0.0010841031 -0.0009187065 -0.0007276077 -0.0005230692 -0.00031735350000000004 -0.0001145808 0.00010565370000000001 0.00033197040000000004 0.0005492619 0.0007420284000000001 0.0009072288 0.0010784133 0.0012391011 0.0013663368000000002 0.0014373612000000001 0.0014418738 0.0014232347999999998 0.0013900770000000002 0.001344951 0.0012906036 0.0012154590000000001 0.0010674261 0.0008627895 0.0006266628000000001 0.0003838653 0.00014744430000000001 -0.00011624850000000001 -0.0003987765 -0.0006853266 -0.0009610857 -0.0012185001000000002 -0.0014778765 -0.0017321517000000002 -0.0019696518 -0.0021790953 -0.0023565582 -0.0025273503000000004 -0.0026847027 -0.0028171377 -0.0029132757000000006 -0.002969487 -0.0030160845 -0.0030552264000000004 -0.0030838716000000004 -0.0030990771 -0.0030966246000000003 -0.0030697452 -0.0030240306 -0.0029661516 -0.0029028771 -0.0028366596000000003 -0.0027525879000000002 -0.002652624 -0.0025413785999999997 -0.0024237567000000002 -0.0023018184 -0.0021672252 -0.0020212524 -0.0018673335 -0.0017085096000000002 -0.0015462522 -0.0013739886000000002 -0.0011944656 -0.0010121958 -0.0008312994000000001 -0.0006538364999999999 -0.0004720572 -0.0002900817 -0.00011379600000000002 5.081580000000001e-05 0.00020159550000000003 0.00035198280000000003 0.0004957974 0.0006241122000000001 0.0007278039 0.0008032428 0.0008726976000000001 0.0009345006000000001 0.0009818829 0.001008468 0.0010088604 0.0009871803000000001 0.0009491175 0.0008998713000000001 0.0008444448 0.0007833285000000001 0.0006967062 0.0005898753 0.00047244960000000004 0.0003542391 0.00024103170000000003 0.00011879909999999999 -7.553700000000001e-06 -0.00012959010000000002 -0.0002388735 -0.000331578 -0.00042732360000000006 -0.0005182623 -0.000591543 -0.0006345108 -0.0006398082 -0.0006335298 -0.0006217578000000001 -0.0006053751 -0.0005849703000000001 -0.0005559327 -0.000489519 -0.0003920076 -0.0002767401 -0.0001565676 -4.01229e-05 8.99577e-05 0.0002312217 0.00037650780000000005 0.0005185566 0.0006527574 0.0007890183 0.0009242982000000001 0.0010529073000000002 0.0011689596 0.0012695121 0.0013674159000000002 0.0014594337 0.0015384042000000002 0.0015976566 0.0016334631000000002 0.0016627950000000001 0.0016878105000000003 0.0017064495 0.0017169461999999999 0.0017163576 0.0016986996000000001 0.0016672095000000002 0.0016268904000000001 0.0015823529999999999 0.0015362460000000002 0.0014774841 0.0014075388000000001 0.0013304322000000002 0.0012506769 0.0011709216 0.0010837107000000001 0.0009914967000000002 0.0008986941 0.0008099136 0.0007267248 0.0006347070000000001 0.0005425911 0.000464013 0.0004126086 0.0003974031 0.000390438 0.0003849444 0.0003812166 0.0003791565 0.0003858273 0.00044684550000000003 0.0005568156 0.0006978834000000001 0.0008526852 0.0010101357000000001 0.0012055509000000002 0.0014360859000000002 0.0016879086 0.0019473831 0.0022051899 0.0024841863000000003 0.0027775053 0.0030703338 0.0033478587000000002 0.0036004662000000006 0.0038557224 0.0041047002 0.0043285644 0.0045084798 0.0046323801 0.0047409768 0.004837311 0.0049120632 0.0049557177 0.0049600341 0.004928445900000001 0.004871449800000001 0.0047985615 0.004719591 0.0046408167000000005 0.0045411471 0.004425585300000001 0.0043069824 0.0041978952 0.004108133700000001 0.004023081 0.0039422466 0.003871026 0.0038146185000000003 0.0037774386000000004 0.0037521288 0.0037326069 0.0037145565000000005 0.0036936612 0.0036660951000000003 0.0036354879000000005 0.0036008586000000004 0.0035593623000000005 0.0035084484 0.0034429176 0.0033398145 0.0032008068000000003 0.0030343311 0.0028485297000000005 0.0026479152 0.0024022728000000003 0.0021137607 0.0017951319000000002 0.0014589432000000002 0.0011142198 0.0007368291000000001 0.0003306951 -9.035010000000001e-05 -0.0005128668 -0.0009262602 -0.0013502484 -0.0017802207000000001 -0.0022026393000000003 -0.0026041626000000003 -0.0029744901000000002 -0.0033366753000000004 -0.0036868923000000003 -0.0040116033 -0.0042972705 -0.004534966800000001 -0.0047606949 -0.0049709232 -0.0051480918 -0.005274444600000001 -0.0053374248 -0.0053800983 -0.0054153162 -0.0054413127 -0.0054562239 -0.0054560277 -0.005418063000000001 -0.005347529100000001 -0.0052573752 -0.005161041000000001 -0.0050693175 -0.0049669992 -0.0048524184 -0.0047312649000000005 -0.0046088361 -0.0044899389000000005 -0.004371041700000001 -0.004250673 -0.0041291271 -0.0040070907 -0.0038848581000000006 -0.0037638027000000004 -0.0036426492000000005 -0.0035197299 -0.0033933771 -0.0032620212 -0.0031267413 -0.0029877336 -0.0028444094999999997 -0.0026962785 -0.0025425558000000004 -0.002380887 -0.0022126455000000002 -0.0020403819 -0.0018667449000000001 -0.0016934022000000002 -0.0015144678 -0.0013320999 -0.0011518902 -0.000979038 -0.0008179578000000001 -0.0006574662000000001 -0.0005002119 -0.0003543372 -0.00022837680000000003 -0.0001283148 -3.35502e-05 5.55246e-05 0.0001281186 0.000173637 0.0001832508 0.0001756971 0.0001602954 0.0001384191 0.000111834 8.0442e-05 2.27592e-05 -6.033150000000001e-05 -0.0001584315 -0.00026143650000000004 -0.00036032130000000003 -0.0004656807 -0.00057879 -0.0006946461 -0.0008084421000000001 -0.0009158616 -0.0010226925000000001 -0.0011287386 -0.0012304683 -0.0013241538000000003 -0.0014068521000000001 -0.0014865093000000001 -0.0015625368 -0.0016301277 -0.0016846713 -0.0017221455000000002 -0.0017534394000000002 -0.0017812998000000001 -0.0018032742000000002 -0.0018169101 -0.0018194607 -0.0018080811 -0.0017850276 -0.0017535375 -0.0017171424000000002 -0.0016783929 -0.0016260075 -0.0015590052 -0.0014818986000000001 -0.0013992003 -0.0013150305000000002 -0.0012227184000000002 -0.0011214792000000002 -0.001014354 -0.0009044820000000001 -0.0007946100000000001 -0.0006808140000000001 -0.000563094 -0.0004440006 -0.0003260844 -0.0002116998 -9.76095e-05 1.61865e-05 0.0001272357 0.0002336742 0.00033334380000000005 0.0004297761 0.0005229711 0.000611163 0.0006922917 0.0007645914 0.0008325747000000001 0.0008967320999999999 0.0009548073000000001 0.0010047402000000001 0.0010445688000000001 0.0010818468 0.0011169666 0.0011458080000000001 0.001164447 0.0011691558 0.0011688615 0.0011680767000000001 0.0011668995 0.0011653299000000002 0.0011630736000000001 0.0011511054 0.0011285424 0.0010993086 0.0010670337 0.0010351512 0.0009994428 0.0009583389 0.0009136053 0.0008668116000000001 0.0008192331000000001 0.0007689078 0.0007154433 0.0006604092 0.0006051789 0.0005509296 0.0004959936 0.00044017470000000007 0.00038523870000000006 0.0003327552 0.0002841957 0.0002368134 0.0001906083 0.0001476405 0.0001096758 7.87743e-05 4.92462e-05 2.08953e-05 -2.7468000000000005e-06 -1.83447e-05 -2.2563e-05 -2.2366800000000004e-05 -2.2072500000000003e-05 -2.1582e-05 -2.07972e-05 -1.97181e-05 -1.15758e-05 4.4145e-06 2.49174e-05 4.69899e-05 6.74928e-05 8.91729e-05 0.0001130112 0.0001375362 0.0001612764 0.00018285840000000002 0.00020463660000000003 0.000226611 0.0002468196 0.0002630061 0.0002734047 0.0002811546 0.0002880216 0.0002934171 0.0002968506 0.0002977335 0.0002925342 0.00028125270000000003 0.0002657529 0.0002479968 0.0002296521 0.0002068929 0.00017864010000000002 0.0001466595 0.00011281500000000001 7.88724e-05 4.27716e-05 3.924e-06 -3.6297e-05 -7.6518e-05 -0.00011536559999999999 -0.00015431130000000001 -0.00019364940000000003 -0.00023210460000000003 -0.0002685978 -0.0003019518 -0.00033393240000000003 -0.00036483390000000004 -0.0003934791 -0.0004187889 -0.00043958610000000004 -0.0004590099 -0.00047755080000000004 -0.0004933449 -0.0005043321 -0.0005086485000000001 -0.0005100219 -0.0005110029 -0.0005117877 -0.0005122782 -0.0005122782 -0.0005079618000000001 -0.000498348 -0.00048510450000000004 -0.0004702914 -0.00045547830000000004 -0.0004389975 -0.0004194756 -0.0003978936 -0.0003749382000000001 -0.00035119800000000005 -0.0003258882 -0.0002986164 -0.0002698731 -0.0002402469 -0.00021013020000000004 -0.00017893440000000003 -0.0001465614 -0.0001135017 -8.02458e-05 -4.72842e-05 -1.41264e-05 1.95219e-05 5.2974000000000005e-05 8.534700000000001e-05 0.0001161504 0.0001463652 0.00017618760000000003 0.0002045385 0.000230535 0.0002529999 0.0002745819 0.0002958696 0.0003144105 0.0003280464 0.0003344229 0.0003371697 0.00033932790000000003 0.0003409956 0.0003419766 0.0003421728 0.0003369735 0.00032490720000000005 0.00030842639999999996 0.0002897874 0.0002713446 0.00025084170000000004 0.00022670910000000002 0.0002004183 0.0001733427 0.0001468557 0.00011968200000000001 9.142920000000001e-05 6.30783e-05 3.60027e-05 1.1183400000000002e-05 -1.26549e-05 -3.61989e-05 -5.80752e-05 -7.69104e-05 -9.133110000000002e-05 -0.00010359360000000001 -0.0001152675 -0.0001249794 -0.0001315521 -0.0001337103 -0.0001325331 -0.00012968820000000002 -0.000125568 -0.0001205649 -0.0001151694 -0.00010732140000000001 -9.62361e-05 -8.3385e-05 -6.97491e-05 -5.67999e-05 -4.37526e-05 -2.9920500000000003e-05 -1.5990300000000002e-05 -2.6487e-06 9.515700000000001e-06 2.0993399999999998e-05 3.21768e-05 4.2673500000000004e-05 5.169870000000001e-05 5.8761900000000004e-05 6.4746e-05 7.04358e-05 7.52427e-05 7.848e-05 7.96572e-05 7.936290000000001e-05 7.87743e-05 7.779330000000001e-05 7.6518e-05 7.50465e-05 7.2594e-05 6.867e-05 6.38631e-05 5.85657e-05 5.32683e-05 4.77747e-05 4.16925e-05 3.52179e-05 2.8449000000000005e-05 2.1680100000000003e-05 1.4715e-05 7.4556e-06 0.0 -7.4556e-06 -1.49112e-05 -2.2366800000000004e-05 -3.00186e-05 -3.75723e-05 -4.4831700000000006e-05 -5.169870000000001e-05 -5.8369500000000004e-05 -6.49422e-05 -7.12206e-05 -7.68123e-05 -8.142300000000001e-05 -8.56413e-05 -8.97615e-05 -9.33912e-05 -9.59418e-05 -9.682470000000002e-05 -9.672660000000001e-05 -9.643230000000001e-05 -9.60399e-05 -9.55494e-05 -9.486270000000001e-05 -9.329310000000001e-05 -9.0252e-05 -8.622990000000001e-05 -8.16192e-05 -7.70085e-05} -time {0.0 0.004 0.008 0.012 0.016 0.02 0.024 0.028 0.032 0.036 0.04 0.044 0.048 0.052 0.056 0.06 0.064 0.068 0.072 0.076 0.08 0.084 0.088 0.092 0.096 0.1 0.104 0.108 0.112 0.116 0.12 0.124 0.128 0.132 0.136 0.14 0.144 0.148 0.152 0.156 0.16 0.164 0.168 0.172 0.176 0.18 0.184 0.188 0.192 0.196 0.2 0.204 0.208 0.212 0.216 0.22 0.224 0.228 0.232 0.236 0.24 0.244 0.248 0.252 0.256 0.26 0.264 0.268 0.272 0.276 0.28 0.284 0.288 0.292 0.296 0.3 0.304 0.308 0.312 0.316 0.32 0.324 0.328 0.332 0.336 0.34 0.344 0.348 0.352 0.356 0.36 0.364 0.368 0.372 0.376 0.38 0.384 0.388 0.392 0.396 0.4 0.404 0.408 0.412 0.416 0.42 0.424 0.428 0.432 0.436 0.44 0.444 0.448 0.452 0.456 0.46 0.464 0.468 0.472 0.476 0.48 0.484 0.488 0.492 0.496 0.5 0.504 0.508 0.512 0.516 0.52 0.524 0.528 0.532 0.536 0.54 0.544 0.548 0.552 0.556 0.56 0.564 0.568 0.572 0.576 0.58 0.584 0.588 0.592 0.596 0.6 0.604 0.608 0.612 0.616 0.62 0.624 0.628 0.632 0.636 0.64 0.644 0.648 0.652 0.656 0.66 0.664 0.668 0.672 0.676 0.68 0.684 0.688 0.692 0.696 0.7 0.704 0.708 0.712 0.716 0.72 0.724 0.728 0.732 0.736 0.74 0.744 0.748 0.752 0.756 0.76 0.764 0.768 0.772 0.776 0.78 0.784 0.788 0.792 0.796 0.8 0.804 0.808 0.812 0.816 0.82 0.824 0.828 0.832 0.836 0.84 0.844 0.848 0.852 0.856 0.86 0.864 0.868 0.872 0.876 0.88 0.884 0.888 0.892 0.896 0.9 0.904 0.908 0.912 0.916 0.92 0.924 0.928 0.932 0.936 0.94 0.944 0.948 0.952 0.956 0.96 0.964 0.968 0.972 0.976 0.98 0.984 0.988 0.992 0.996 1.0 1.004 1.008 1.012 1.016 1.02 1.024 1.028 1.032 1.036 1.04 1.044 1.048 1.052 1.056 1.06 1.064 1.068 1.072 1.076 1.08 1.084 1.088 1.092 1.096 1.1 1.104 1.108 1.112 1.116 1.12 1.124 1.128 1.132 1.136 1.14 1.144 1.148 1.152 1.156 1.16 1.164 1.168 1.172 1.176 1.18 1.184 1.188 1.192 1.196 1.2 1.204 1.208 1.212 1.216 1.22 1.224 1.228 1.232 1.236 1.24 1.244 1.248 1.252 1.256 1.26 1.264 1.268 1.272 1.276 1.28 1.284 1.288 1.292 1.296 1.3 1.304 1.308 1.312 1.316 1.32 1.324 1.328 1.332 1.336 1.34 1.344 1.348 1.352 1.356 1.36 1.364 1.368 1.372 1.376 1.38 1.384 1.388 1.392 1.396 1.4 1.404 1.408 1.412 1.416 1.42 1.424 1.428 1.432 1.436 1.44 1.444 1.448 1.452 1.456 1.46 1.464 1.468 1.472 1.476 1.48 1.484 1.488 1.492 1.496 1.5 1.504 1.508 1.512 1.516 1.52 1.524 1.528 1.532 1.536 1.54 1.544 1.548 1.552 1.556 1.56 1.564 1.568 1.572 1.576 1.58 1.584 1.588 1.592 1.596 1.6 1.604 1.608 1.612 1.616 1.62 1.624 1.628 1.632 1.636 1.64 1.644 1.648 1.652 1.656 1.66 1.664 1.668 1.672 1.676 1.68 1.684 1.688 1.692 1.696 1.7 1.704 1.708 1.712 1.716 1.72 1.724 1.728 1.732 1.736 1.74 1.744 1.748 1.752 1.756 1.76 1.764 1.768 1.772 1.776 1.78 1.784 1.788 1.792 1.796 1.8 1.804 1.808 1.812 1.816 1.82 1.824 1.828 1.832 1.836 1.84 1.844 1.848 1.852 1.856 1.86 1.864 1.868 1.872 1.876 1.88 1.884 1.888 1.892 1.896 1.9 1.904 1.908 1.912 1.916 1.92 1.924 1.928 1.932 1.936 1.94 1.944 1.948 1.952 1.956 1.96 1.964 1.968 1.972 1.976 1.98 1.984 1.988 1.992 1.996 2.0 2.004 2.008 2.012 2.016 2.02 2.024 2.028 2.032 2.036 2.04 2.044 2.048 2.052 2.056 2.06 2.064 2.068 2.072 2.076 2.08 2.084 2.088 2.092 2.096 2.1 2.104 2.108 2.112 2.116 2.12 2.124 2.128 2.132 2.136 2.14 2.144 2.148 2.152 2.156 2.16 2.164 2.168 2.172 2.176 2.18 2.184 2.188 2.192 2.196 2.2 2.204 2.208 2.212 2.216 2.22 2.224 2.228 2.232 2.236 2.24 2.244 2.248 2.252 2.256 2.26 2.264 2.268 2.272 2.276 2.28 2.284 2.288 2.292 2.296 2.3 2.304 2.308 2.312 2.316 2.32 2.324 2.328 2.332 2.336 2.34 2.344 2.348 2.352 2.356 2.36 2.364 2.368 2.372 2.376 2.38 2.384 2.388 2.392 2.396 2.4 2.404 2.408 2.412 2.416 2.42 2.424 2.428 2.432 2.436 2.44 2.444 2.448 2.452 2.456 2.46 2.464 2.468 2.472 2.476 2.48 2.484 2.488 2.492 2.496 2.5 2.504 2.508 2.512 2.516 2.52 2.524 2.528 2.532 2.536 2.54 2.544 2.548 2.552 2.556 2.56 2.564 2.568 2.572 2.576 2.58 2.584 2.588 2.592 2.596 2.6 2.604 2.608 2.612 2.616 2.62 2.624 2.628 2.632 2.636 2.64 2.644 2.648 2.652 2.656 2.66 2.664 2.668 2.672 2.676 2.68 2.684 2.688 2.692 2.696 2.7 2.704 2.708 2.712 2.716 2.72 2.724 2.728 2.732 2.736 2.74 2.744 2.748 2.752 2.756 2.76 2.764 2.768 2.772 2.776 2.78 2.784 2.788 2.792 2.796 2.8 2.804 2.808 2.812 2.816 2.82 2.824 2.828 2.832 2.836 2.84 2.844 2.848 2.852 2.856 2.86 2.864 2.868 2.872 2.876 2.88 2.884 2.888 2.892 2.896 2.9 2.904 2.908 2.912 2.916 2.92 2.924 2.928 2.932 2.936 2.94 2.944 2.948 2.952 2.956 2.96 2.964 2.968 2.972 2.976 2.98 2.984 2.988 2.992 2.996 3.0 3.004 3.008 3.012 3.016 3.02 3.024 3.028 3.032 3.036 3.04 3.044 3.048 3.052 3.056 3.06 3.064 3.068 3.072 3.076 3.08 3.084 3.088 3.092 3.096 3.1 3.104 3.108 3.112 3.116 3.12 3.124 3.128 3.132 3.136 3.14 3.144 3.148 3.152 3.156 3.16 3.164 3.168 3.172 3.176 3.18 3.184 3.188 3.192 3.196 3.2 3.204 3.208 3.212 3.216 3.22 3.224 3.228 3.232 3.236 3.24 3.244 3.248 3.252 3.256 3.26 3.264 3.268 3.272 3.276 3.28 3.284 3.288 3.292 3.296 3.3 3.304 3.308 3.312 3.316 3.32 3.324 3.328 3.332 3.336 3.34 3.344 3.348 3.352 3.356 3.36 3.364 3.368 3.372 3.376 3.38 3.384 3.388 3.392 3.396 3.4 3.404 3.408 3.412 3.416 3.42 3.424 3.428 3.432 3.436 3.44 3.444 3.448 3.452 3.456 3.46 3.464 3.468 3.472 3.476 3.48 3.484 3.488 3.492 3.496 3.5 3.504 3.508 3.512 3.516 3.52 3.524 3.528 3.532 3.536 3.54 3.544 3.548 3.552 3.556 3.56 3.564 3.568 3.572 3.576 3.58 3.584 3.588 3.592 3.596 3.6 3.604 3.608 3.612 3.616 3.62 3.624 3.628 3.632 3.636 3.64 3.644 3.648 3.652 3.656 3.66 3.664 3.668 3.672 3.676 3.68 3.684 3.688 3.692 3.696 3.7 3.704 3.708 3.712 3.716 3.72 3.724 3.728 3.732 3.736 3.74 3.744 3.748 3.752 3.756 3.76 3.764 3.768 3.772 3.776 3.78 3.784 3.788 3.792 3.796 3.8 3.804 3.808 3.812 3.816 3.82 3.824 3.828 3.832 3.836 3.84 3.844 3.848 3.852 3.856 3.86 3.864 3.868 3.872 3.876 3.88 3.884 3.888 3.892 3.896 3.9 3.904 3.908 3.912 3.916 3.92 3.924 3.928 3.932 3.936 3.94 3.944 3.948 3.952 3.956 3.96 3.964 3.968 3.972 3.976 3.98 3.984 3.988 3.992 3.996 4.0 4.004 4.008 4.012 4.016 4.02 4.024 4.028 4.032 4.036 4.04 4.044 4.048 4.052 4.056 4.06 4.064 4.068 4.072 4.076 4.08 4.084 4.088 4.092 4.096 4.1 4.104 4.108 4.112 4.116 4.12 4.124 4.128 4.132 4.136 4.14 4.144 4.148 4.152 4.156 4.16 4.164 4.168 4.172 4.176 4.18 4.184 4.188 4.192 4.196 4.2 4.204 4.208 4.212 4.216 4.22 4.224 4.228 4.232 4.236 4.24 4.244 4.248 4.252 4.256 4.26 4.264 4.268 4.272 4.276 4.28 4.284 4.288 4.292 4.296 4.3 4.304 4.308 4.312 4.316 4.32 4.324 4.328 4.332 4.336 4.34 4.344 4.348 4.352 4.356 4.36 4.364 4.368 4.372 4.376 4.38 4.384 4.388 4.392 4.396 4.4 4.404 4.408 4.412 4.416 4.42 4.424 4.428 4.432 4.436 4.44 4.444 4.448 4.452 4.456 4.46 4.464 4.468 4.472 4.476 4.48 4.484 4.488 4.492 4.496 4.5 4.504 4.508 4.512 4.516 4.52 4.524 4.528 4.532 4.536 4.54 4.544 4.548 4.552 4.556 4.56 4.564 4.568 4.572 4.576 4.58 4.584 4.588 4.592 4.596 4.6 4.604 4.608 4.612 4.616 4.62 4.624 4.628 4.632 4.636 4.64 4.644 4.648 4.652 4.656 4.66 4.664 4.668 4.672 4.676 4.68 4.684 4.688 4.692 4.696 4.7 4.704 4.708 4.712 4.716 4.72 4.724 4.728 4.732 4.736 4.74 4.744 4.748 4.752 4.756 4.76 4.764 4.768 4.772 4.776 4.78 4.784 4.788 4.792 4.796 4.8 4.804 4.808 4.812 4.816 4.82 4.824 4.828 4.832 4.836 4.84 4.844 4.848 4.852 4.856 4.86 4.864 4.868 4.872 4.876 4.88 4.884 4.888 4.892 4.896 4.9 4.904 4.908 4.912 4.916 4.92 4.924 4.928 4.932 4.936 4.94 4.944 4.948 4.952 4.956 4.96 4.964 4.968 4.972 4.976 4.98 4.984 4.988 4.992 4.996 5.0 5.004 5.008 5.012 5.016 5.02 5.024 5.028 5.032 5.036 5.04 5.044 5.048 5.052 5.056 5.06 5.064 5.068 5.072 5.076 5.08 5.084 5.088 5.092 5.096 5.1 5.104 5.108 5.112 5.116 5.12 5.124 5.128 5.132 5.136 5.14 5.144 5.148 5.152 5.156 5.16 5.164 5.168 5.172 5.176 5.18 5.184 5.188 5.192 5.196 5.2 5.204 5.208 5.212 5.216 5.22 5.224 5.228 5.232 5.236 5.24 5.244 5.248 5.252 5.256 5.26 5.264 5.268 5.272 5.276 5.28 5.284 5.288 5.292 5.296 5.3 5.304 5.308 5.312 5.316 5.32 5.324 5.328 5.332 5.336 5.34 5.344 5.348 5.352 5.356 5.36 5.364 5.368 5.372 5.376 5.38 5.384 5.388 5.392 5.396 5.4 5.404 5.408 5.412 5.416 5.42 5.424 5.428 5.432 5.436 5.44 5.444 5.448 5.452 5.456 5.46 5.464 5.468 5.472 5.476 5.48 5.484 5.488 5.492 5.496 5.5 5.504 5.508 5.512 5.516 5.52 5.524 5.528 5.532 5.536 5.54 5.544 5.548 5.552 5.556 5.56 5.564 5.568 5.572 5.576 5.58 5.584 5.588 5.592 5.596 5.6 5.604 5.608 5.612 5.616 5.62 5.624 5.628 5.632 5.636 5.64 5.644 5.648 5.652 5.656 5.66 5.664 5.668 5.672 5.676 5.68 5.684 5.688 5.692 5.696 5.7 5.704 5.708 5.712 5.716 5.72 5.724 5.728 5.732 5.736 5.74 5.744 5.748 5.752 5.756 5.76 5.764 5.768 5.772 5.776 5.78 5.784 5.788 5.792 5.796 5.8 5.804 5.808 5.812 5.816 5.82 5.824 5.828 5.832 5.836 5.84 5.844 5.848 5.852 5.856 5.86 5.864 5.868 5.872 5.876 5.88 5.884 5.888 5.892 5.896 5.9 5.904 5.908 5.912 5.916 5.92 5.924 5.928 5.932 5.936 5.94 5.944 5.948 5.952 5.956 5.96 5.964 5.968 5.972 5.976 5.98 5.984 5.988 5.992 5.996 6.0 6.004 6.008 6.012 6.016 6.02 6.024 6.028 6.032 6.036 6.04 6.044 6.048 6.052 6.056 6.06 6.064 6.068 6.072 6.076 6.08 6.084 6.088 6.092 6.096 6.1 6.104 6.108 6.112 6.116 6.12 6.124 6.128 6.132 6.136 6.14 6.144 6.148 6.152 6.156 6.16 6.164 6.168 6.172 6.176 6.18 6.184 6.188 6.192 6.196 6.2 6.204 6.208 6.212 6.216 6.22 6.224 6.228 6.232 6.236 6.24 6.244 6.248 6.252 6.256 6.26 6.264 6.268 6.272 6.276 6.28 6.284 6.288 6.292 6.296 6.3 6.304 6.308 6.312 6.316 6.32 6.324 6.328 6.332 6.336 6.34 6.344 6.348 6.352 6.356 6.36 6.364 6.368 6.372 6.376 6.38 6.384 6.388 6.392 6.396 6.4 6.404 6.408 6.412 6.416 6.42 6.424 6.428 6.432 6.436 6.44 6.444 6.448 6.452 6.456 6.46 6.464 6.468 6.472 6.476 6.48 6.484 6.488 6.492 6.496 6.5 6.504 6.508 6.512 6.516 6.52 6.524 6.528 6.532 6.536 6.54 6.544 6.548 6.552 6.556 6.56 6.564 6.568 6.572 6.576 6.58 6.584 6.588 6.592 6.596 6.6 6.604 6.608 6.612 6.616 6.62 6.624 6.628 6.632 6.636 6.64 6.644 6.648 6.652 6.656 6.66 6.664 6.668 6.672 6.676 6.68 6.684 6.688 6.692 6.696 6.7 6.704 6.708 6.712 6.716 6.72 6.724 6.728 6.732 6.736 6.74 6.744 6.748 6.752 6.756 6.76 6.764 6.768 6.772 6.776 6.78 6.784 6.788 6.792 6.796 6.8 6.804 6.808 6.812 6.816 6.82 6.824 6.828 6.832 6.836 6.84 6.844 6.848 6.852 6.856 6.86 6.864 6.868 6.872 6.876 6.88 6.884 6.888 6.892 6.896 6.9 6.904 6.908 6.912 6.916 6.92 6.924 6.928 6.932 6.936 6.94 6.944 6.948 6.952 6.956 6.96 6.964 6.968 6.972 6.976 6.98 6.984 6.988 6.992 6.996 7.0 7.004 7.008 7.012 7.016 7.02 7.024 7.028 7.032 7.036 7.04 7.044 7.048 7.052 7.056 7.06 7.064 7.068 7.072 7.076 7.08 7.084 7.088 7.092 7.096 7.1 7.104 7.108 7.112 7.116 7.12 7.124 7.128 7.132 7.136 7.14 7.144 7.148 7.152 7.156 7.16 7.164 7.168 7.172 7.176 7.18 7.184 7.188 7.192 7.196 7.2 7.204 7.208 7.212 7.216 7.22 7.224 7.228 7.232 7.236 7.24 7.244 7.248 7.252 7.256 7.26 7.264 7.268 7.272 7.276 7.28 7.284 7.288 7.292 7.296 7.3 7.304 7.308 7.312 7.316 7.32 7.324 7.328 7.332 7.336 7.34 7.344 7.348 7.352 7.356 7.36 7.364 7.368 7.372 7.376 7.38 7.384 7.388 7.392 7.396 7.4 7.404 7.408 7.412 7.416 7.42 7.424 7.428 7.432 7.436 7.44 7.444 7.448 7.452 7.456 7.46 7.464 7.468 7.472 7.476 7.48 7.484 7.488 7.492 7.496 7.5 7.504 7.508 7.512 7.516 7.52 7.524 7.528 7.532 7.536 7.54 7.544 7.548 7.552 7.556 7.56 7.564 7.568 7.572 7.576 7.58 7.584 7.588 7.592 7.596 7.6 7.604 7.608 7.612 7.616 7.62 7.624 7.628 7.632 7.636 7.64 7.644 7.648 7.652 7.656 7.66 7.664 7.668 7.672 7.676 7.68 7.684 7.688 7.692 7.696 7.7 7.704 7.708 7.712 7.716 7.72 7.724 7.728 7.732 7.736 7.74 7.744 7.748 7.752 7.756 7.76 7.764 7.768 7.772 7.776 7.78 7.784 7.788 7.792 7.796 7.8 7.804 7.808 7.812 7.816 7.82 7.824 7.828 7.832 7.836 7.84 7.844 7.848 7.852 7.856 7.86 7.864 7.868 7.872 7.876 7.88 7.884 7.888 7.892 7.896 7.9 7.904 7.908 7.912 7.916 7.92 7.924 7.928 7.932 7.936 7.94 7.944 7.948 7.952 7.956 7.96 7.964 7.968 7.972 7.976 7.98 7.984 7.988 7.992 7.996 8.0 8.004 8.008 8.012 8.016 8.02 8.024 8.028 8.032 8.036 8.04 8.044 8.048 8.052 8.056 8.06 8.064 8.068 8.072 8.076 8.08 8.084 8.088 8.092 8.096 8.1 8.104 8.108 8.112 8.116 8.12 8.124 8.128 8.132 8.136 8.14 8.144 8.148 8.152 8.156 8.16 8.164 8.168 8.172 8.176 8.18 8.184 8.188 8.192 8.196 8.2 8.204 8.208 8.212 8.216 8.22 8.224 8.228 8.232 8.236 8.24 8.244 8.248 8.252 8.256 8.26 8.264 8.268 8.272 8.276 8.28 8.284 8.288 8.292 8.296 8.3 8.304 8.308 8.312 8.316 8.32 8.324 8.328 8.332 8.336 8.34 8.344 8.348 8.352 8.356 8.36 8.364 8.368 8.372 8.376 8.38 8.384 8.388 8.392 8.396 8.4 8.404 8.408 8.412 8.416 8.42 8.424 8.428 8.432 8.436 8.44 8.444 8.448 8.452 8.456 8.46 8.464 8.468 8.472 8.476 8.48 8.484 8.488 8.492 8.496 8.5 8.504 8.508 8.512 8.516 8.52 8.524 8.528 8.532 8.536 8.54 8.544 8.548 8.552 8.556 8.56 8.564 8.568 8.572 8.576 8.58 8.584 8.588 8.592 8.596 8.6 8.604 8.608 8.612 8.616 8.62 8.624 8.628 8.632 8.636 8.64 8.644 8.648 8.652 8.656 8.66 8.664 8.668 8.672 8.676 8.68 8.684 8.688 8.692 8.696 8.7 8.704 8.708 8.712 8.716 8.72 8.724 8.728 8.732 8.736 8.74 8.744 8.748 8.752 8.756 8.76 8.764 8.768 8.772 8.776 8.78 8.784 8.788 8.792 8.796 8.8 8.804 8.808 8.812 8.816 8.82 8.824 8.828 8.832 8.836 8.84 8.844 8.848 8.852 8.856 8.86 8.864 8.868 8.872 8.876 8.88 8.884 8.888 8.892 8.896 8.9 8.904 8.908 8.912 8.916 8.92 8.924 8.928 8.932 8.936 8.94 8.944 8.948 8.952 8.956 8.96 8.964 8.968 8.972 8.976 8.98 8.984 8.988 8.992 8.996 9.0 9.004 9.008 9.012 9.016 9.02 9.024 9.028 9.032 9.036 9.04 9.044 9.048 9.052 9.056 9.06 9.064 9.068 9.072 9.076 9.08 9.084 9.088 9.092 9.096 9.1 9.104 9.108 9.112 9.116 9.12 9.124 9.128 9.132 9.136 9.14 9.144 9.148 9.152 9.156 9.16 9.164 9.168 9.172 9.176 9.18 9.184 9.188 9.192 9.196 9.2 9.204 9.208 9.212 9.216 9.22 9.224 9.228 9.232 9.236 9.24 9.244 9.248 9.252 9.256 9.26 9.264 9.268 9.272 9.276 9.28 9.284 9.288 9.292 9.296 9.3 9.304 9.308 9.312 9.316 9.32 9.324 9.328 9.332 9.336 9.34 9.344 9.348 9.352 9.356 9.36 9.364 9.368 9.372 9.376 9.38 9.384 9.388 9.392 9.396 9.4 9.404 9.408 9.412 9.416 9.42 9.424 9.428 9.432 9.436 9.44 9.444 9.448 9.452 9.456 9.46 9.464 9.468 9.472 9.476 9.48 9.484 9.488 9.492 9.496 9.5 9.504 9.508 9.512 9.516 9.52 9.524 9.528 9.532 9.536 9.54 9.544 9.548 9.552 9.556 9.56 9.564 9.568 9.572 9.576 9.58 9.584 9.588 9.592 9.596 9.6 9.604 9.608 9.612 9.616 9.62 9.624 9.628 9.632 9.636 9.64 9.644 9.648 9.652 9.656 9.66 9.664 9.668 9.672 9.676 9.68 9.684 9.688 9.692 9.696 9.7 9.704 9.708 9.712 9.716 9.72 9.724 9.728 9.732 9.736 9.74 9.744 9.748 9.752 9.756 9.76 9.764 9.768 9.772 9.776 9.78 9.784 9.788 9.792 9.796 9.8 9.804 9.808 9.812 9.816 9.82 9.824 9.828 9.832 9.836 9.84 9.844 9.848 9.852 9.856 9.86 9.864 9.868 9.872 9.876 9.88 9.884 9.888 9.892 9.896 9.9 9.904 9.908 9.912 9.916 9.92 9.924 9.928 9.932 9.936 9.94 9.944 9.948 9.952 9.956 9.96 9.964 9.968 9.972 9.976 9.98 9.984 9.988 9.992 9.996 10.0 10.004 10.008 10.012 10.016 10.02 10.024 10.028 10.032 10.036 10.04 10.044 10.048 10.052 10.056 10.06 10.064 10.068 10.072 10.076 10.08 10.084 10.088 10.092 10.096 10.1 10.104 10.108 10.112 10.116 10.12 10.124 10.128 10.132 10.136 10.14 10.144 10.148 10.152 10.156 10.16 10.164 10.168 10.172 10.176 10.18 10.184 10.188 10.192 10.196 10.2 10.204 10.208 10.212 10.216 10.22 10.224 10.228 10.232 10.236 10.24 10.244 10.248 10.252 10.256 10.26 10.264 10.268 10.272 10.276 10.28 10.284 10.288 10.292 10.296 10.3 10.304 10.308 10.312 10.316 10.32 10.324 10.328 10.332 10.336 10.34 10.344 10.348 10.352 10.356 10.36 10.364 10.368 10.372 10.376 10.38 10.384 10.388 10.392 10.396 10.4 10.404 10.408 10.412 10.416 10.42 10.424 10.428 10.432 10.436 10.44 10.444 10.448 10.452 10.456 10.46 10.464 10.468 10.472 10.476 10.48 10.484 10.488 10.492 10.496 10.5 10.504 10.508 10.512 10.516 10.52 10.524 10.528 10.532 10.536 10.54 10.544 10.548 10.552 10.556 10.56 10.564 10.568 10.572 10.576 10.58 10.584 10.588 10.592 10.596 10.6 10.604 10.608 10.612 10.616 10.62 10.624 10.628 10.632 10.636 10.64 10.644 10.648 10.652 10.656 10.66 10.664 10.668 10.672 10.676 10.68 10.684 10.688 10.692 10.696 10.7 10.704 10.708 10.712 10.716 10.72 10.724 10.728 10.732 10.736 10.74 10.744 10.748 10.752 10.756 10.76 10.764 10.768 10.772 10.776 10.78 10.784 10.788 10.792 10.796 10.8 10.804 10.808 10.812 10.816 10.82 10.824 10.828 10.832 10.836 10.84 10.844 10.848 10.852 10.856 10.86 10.864 10.868 10.872 10.876 10.88 10.884 10.888 10.892 10.896 10.9 10.904 10.908 10.912 10.916 10.92 10.924 10.928 10.932 10.936 10.94 10.944 10.948 10.952 10.956 10.96 10.964 10.968 10.972 10.976 10.98 10.984 10.988 10.992 10.996 11.0 11.004 11.008 11.012 11.016 11.02 11.024 11.028 11.032 11.036 11.04 11.044 11.048 11.052 11.056 11.06 11.064 11.068 11.072 11.076 11.08 11.084 11.088 11.092 11.096 11.1 11.104 11.108 11.112 11.116 11.12 11.124 11.128 11.132 11.136 11.14 11.144 11.148 11.152 11.156 11.16 11.164 11.168 11.172 11.176 11.18 11.184 11.188 11.192 11.196 11.2 11.204 11.208 11.212 11.216 11.22 11.224 11.228 11.232 11.236 11.24 11.244 11.248 11.252 11.256 11.26 11.264 11.268 11.272 11.276 11.28 11.284 11.288 11.292 11.296 11.3 11.304 11.308 11.312 11.316 11.32 11.324 11.328 11.332 11.336 11.34 11.344 11.348 11.352 11.356 11.36 11.364 11.368 11.372 11.376 11.38 11.384 11.388 11.392 11.396 11.4 11.404 11.408 11.412 11.416 11.42 11.424 11.428 11.432 11.436 11.44 11.444 11.448 11.452 11.456 11.46 11.464 11.468 11.472 11.476 11.48 11.484 11.488 11.492 11.496 11.5 11.504 11.508 11.512 11.516 11.52 11.524 11.528 11.532 11.536 11.54 11.544 11.548 11.552 11.556 11.56 11.564 11.568 11.572 11.576 11.58 11.584 11.588 11.592 11.596 11.6 11.604 11.608 11.612 11.616 11.62 11.624 11.628 11.632 11.636 11.64 11.644 11.648 11.652 11.656 11.66 11.664 11.668 11.672 11.676 11.68 11.684 11.688 11.692 11.696 11.7 11.704 11.708 11.712 11.716 11.72 11.724 11.728 11.732 11.736 11.74 11.744 11.748 11.752 11.756 11.76 11.764 11.768 11.772 11.776 11.78 11.784 11.788 11.792 11.796 11.8 11.804 11.808 11.812 11.816 11.82 11.824 11.828 11.832 11.836 11.84 11.844 11.848 11.852 11.856 11.86 11.864 11.868 11.872 11.876 11.88 11.884 11.888 11.892 11.896 11.9 11.904 11.908 11.912 11.916 11.92 11.924 11.928 11.932 11.936 11.94 11.944 11.948 11.952 11.956 11.96 11.964 11.968 11.972 11.976 11.98 11.984 11.988 11.992 11.996 12.0 12.004 12.008 12.012 12.016 12.02 12.024 12.028 12.032 12.036 12.04 12.044 12.048 12.052 12.056 12.06 12.064 12.068 12.072 12.076 12.08 12.084 12.088 12.092 12.096 12.1 12.104 12.108 12.112 12.116 12.12 12.124 12.128 12.132 12.136 12.14 12.144 12.148 12.152 12.156 12.16 12.164 12.168 12.172 12.176 12.18 12.184 12.188 12.192 12.196 12.2 12.204 12.208 12.212 12.216 12.22 12.224 12.228 12.232 12.236 12.24 12.244 12.248 12.252 12.256 12.26 12.264 12.268 12.272 12.276 12.28 12.284 12.288 12.292 12.296 12.3 12.304 12.308 12.312 12.316 12.32 12.324 12.328 12.332 12.336 12.34 12.344 12.348 12.352 12.356 12.36 12.364 12.368 12.372 12.376 12.38 12.384 12.388 12.392 12.396 12.4 12.404 12.408 12.412 12.416 12.42 12.424 12.428 12.432 12.436 12.44 12.444 12.448 12.452 12.456 12.46 12.464 12.468 12.472 12.476 12.48 12.484 12.488 12.492 12.496 12.5 12.504 12.508 12.512 12.516 12.52 12.524 12.528 12.532 12.536 12.54 12.544 12.548 12.552 12.556 12.56 12.564 12.568 12.572 12.576 12.58 12.584 12.588 12.592 12.596 12.6 12.604 12.608 12.612 12.616 12.62 12.624 12.628 12.632 12.636 12.64 12.644 12.648 12.652 12.656 12.66 12.664 12.668 12.672 12.676 12.68 12.684 12.688 12.692 12.696 12.7 12.704 12.708 12.712 12.716 12.72 12.724 12.728 12.732 12.736 12.74 12.744 12.748 12.752 12.756 12.76 12.764 12.768 12.772 12.776 12.78 12.784 12.788 12.792 12.796 12.8 12.804 12.808 12.812 12.816 12.82 12.824 12.828 12.832 12.836 12.84 12.844 12.848 12.852 12.856 12.86 12.864 12.868 12.872 12.876 12.88 12.884 12.888 12.892 12.896 12.9 12.904 12.908 12.912 12.916 12.92 12.924 12.928 12.932 12.936 12.94 12.944 12.948 12.952 12.956 12.96 12.964 12.968 12.972 12.976 12.98 12.984 12.988 12.992 12.996 13.0 13.004 13.008 13.012 13.016 13.02 13.024 13.028 13.032 13.036 13.04 13.044 13.048 13.052 13.056 13.06 13.064 13.068 13.072 13.076 13.08 13.084 13.088 13.092 13.096 13.1 13.104 13.108 13.112 13.116 13.12 13.124 13.128 13.132 13.136 13.14 13.144 13.148 13.152 13.156 13.16 13.164 13.168 13.172 13.176 13.18 13.184 13.188 13.192 13.196 13.2 13.204 13.208 13.212 13.216 13.22 13.224 13.228 13.232 13.236 13.24 13.244 13.248 13.252 13.256 13.26 13.264 13.268 13.272 13.276 13.28 13.284 13.288 13.292 13.296 13.3 13.304 13.308 13.312 13.316 13.32 13.324 13.328 13.332 13.336 13.34 13.344 13.348 13.352 13.356 13.36 13.364 13.368 13.372 13.376 13.38 13.384 13.388 13.392 13.396 13.4 13.404 13.408 13.412 13.416 13.42 13.424 13.428 13.432 13.436 13.44 13.444 13.448 13.452 13.456 13.46 13.464 13.468 13.472 13.476 13.48 13.484 13.488 13.492 13.496 13.5 13.504 13.508 13.512 13.516 13.52 13.524 13.528 13.532 13.536 13.54 13.544 13.548 13.552 13.556 13.56 13.564 13.568 13.572 13.576 13.58 13.584 13.588 13.592 13.596 13.6 13.604 13.608 13.612 13.616 13.62 13.624 13.628 13.632 13.636 13.64 13.644 13.648 13.652 13.656 13.66 13.664 13.668 13.672 13.676 13.68 13.684 13.688 13.692 13.696 13.7 13.704 13.708 13.712 13.716 13.72 13.724 13.728 13.732 13.736 13.74 13.744 13.748 13.752 13.756 13.76 13.764 13.768 13.772 13.776 13.78 13.784 13.788 13.792 13.796 13.8 13.804 13.808 13.812 13.816 13.82 13.824 13.828 13.832 13.836 13.84 13.844 13.848 13.852 13.856 13.86 13.864 13.868 13.872 13.876 13.88 13.884 13.888 13.892 13.896 13.9 13.904 13.908 13.912 13.916 13.92 13.924 13.928 13.932 13.936 13.94 13.944 13.948 13.952 13.956 13.96 13.964 13.968 13.972 13.976 13.98 13.984 13.988 13.992 13.996 14.0 14.004 14.008 14.012 14.016 14.02 14.024 14.028 14.032 14.036 14.04 14.044 14.048 14.052 14.056 14.06 14.064 14.068 14.072 14.076 14.08 14.084 14.088 14.092 14.096 14.1 14.104 14.108 14.112 14.116 14.12 14.124 14.128 14.132 14.136 14.14 14.144 14.148 14.152 14.156 14.16 14.164 14.168 14.172 14.176 14.18 14.184 14.188 14.192 14.196 14.2 14.204 14.208 14.212 14.216 14.22 14.224 14.228 14.232 14.236 14.24 14.244 14.248 14.252 14.256 14.26 14.264 14.268 14.272 14.276 14.28 14.284 14.288 14.292 14.296 14.3 14.304 14.308 14.312 14.316 14.32 14.324 14.328 14.332 14.336 14.34 14.344 14.348 14.352 14.356 14.36 14.364 14.368 14.372 14.376 14.38 14.384 14.388 14.392 14.396 14.4 14.404 14.408 14.412 14.416 14.42 14.424 14.428 14.432 14.436 14.44 14.444 14.448 14.452 14.456 14.46 14.464 14.468 14.472 14.476 14.48 14.484 14.488 14.492 14.496 14.5 14.504 14.508 14.512 14.516 14.52 14.524 14.528 14.532 14.536 14.54 14.544 14.548 14.552 14.556 14.56 14.564 14.568 14.572 14.576 14.58 14.584 14.588 14.592 14.596 14.6 14.604 14.608 14.612 14.616 14.62 14.624 14.628 14.632 14.636 14.64 14.644 14.648 14.652 14.656 14.66 14.664 14.668 14.672 14.676 14.68 14.684 14.688 14.692 14.696 14.7 14.704 14.708 14.712 14.716 14.72 14.724 14.728 14.732 14.736 14.74 14.744 14.748 14.752 14.756 14.76 14.764 14.768 14.772 14.776 14.78 14.784 14.788 14.792 14.796 14.8 14.804 14.808 14.812 14.816 14.82 14.824 14.828 14.832 14.836 14.84 14.844 14.848 14.852 14.856 14.86 14.864 14.868 14.872 14.876 14.88 14.884 14.888 14.892 14.896 14.9 14.904 14.908 14.912 14.916 14.92 14.924 14.928 14.932 14.936 14.94 14.944 14.948 14.952 14.956 14.96 14.964 14.968 14.972 14.976 14.98 14.984 14.988 14.992 14.996 15.0 15.004 15.008 15.012 15.016 15.02 15.024 15.028 15.032 15.036 15.04 15.044 15.048 15.052 15.056 15.06 15.064 15.068 15.072 15.076 15.08 15.084 15.088 15.092 15.096 15.1 15.104 15.108 15.112 15.116 15.12 15.124 15.128 15.132 15.136 15.14 15.144 15.148 15.152 15.156 15.16 15.164 15.168 15.172 15.176 15.18 15.184 15.188 15.192 15.196 15.2 15.204 15.208 15.212 15.216 15.22 15.224 15.228 15.232 15.236 15.24 15.244 15.248 15.252 15.256 15.26 15.264 15.268 15.272 15.276 15.28 15.284 15.288 15.292 15.296 15.3 15.304 15.308 15.312 15.316 15.32 15.324 15.328 15.332 15.336 15.34 15.344 15.348 15.352 15.356 15.36 15.364 15.368 15.372 15.376 15.38 15.384 15.388 15.392 15.396 15.4 15.404 15.408 15.412 15.416 15.42 15.424 15.428 15.432 15.436 15.44 15.444 15.448 15.452 15.456 15.46 15.464 15.468 15.472 15.476 15.48 15.484 15.488 15.492 15.496 15.5 15.504 15.508 15.512 15.516 15.52 15.524 15.528 15.532 15.536 15.54 15.544 15.548 15.552 15.556 15.56 15.564 15.568 15.572 15.576 15.58 15.584 15.588 15.592 15.596 15.6 15.604 15.608 15.612 15.616 15.62 15.624 15.628 15.632 15.636 15.64 15.644 15.648 15.652 15.656 15.66 15.664 15.668 15.672 15.676 15.68 15.684 15.688 15.692 15.696 15.7 15.704 15.708 15.712 15.716 15.72 15.724 15.728 15.732 15.736 15.74 15.744 15.748 15.752 15.756 15.76 15.764 15.768 15.772 15.776 15.78 15.784 15.788 15.792 15.796 15.8 15.804 15.808 15.812 15.816 15.82 15.824 15.828 15.832 15.836 15.84 15.844 15.848 15.852 15.856 15.86 15.864 15.868 15.872 15.876 15.88 15.884 15.888 15.892 15.896 15.9 15.904 15.908 15.912 15.916 15.92 15.924 15.928 15.932 15.936 15.94 15.944 15.948 15.952 15.956 15.96 15.964 15.968 15.972 15.976 15.98 15.984 15.988 15.992 15.996 16.0 16.004 16.008 16.012 16.016 16.02 16.024 16.028 16.032 16.036 16.04 16.044 16.048 16.052 16.056 16.06 16.064 16.068 16.072 16.076 16.08 16.084 16.088 16.092 16.096 16.1 16.104 16.108 16.112 16.116 16.12 16.124 16.128 16.132 16.136 16.14 16.144 16.148 16.152 16.156 16.16 16.164 16.168 16.172 16.176 16.18 16.184 16.188 16.192 16.196 16.2 16.204 16.208 16.212 16.216 16.22 16.224 16.228 16.232 16.236 16.24 16.244 16.248 16.252 16.256 16.26 16.264 16.268 16.272 16.276 16.28 16.284 16.288 16.292 16.296 16.3 16.304 16.308 16.312 16.316 16.32 16.324 16.328 16.332 16.336 16.34 16.344 16.348 16.352 16.356 16.36 16.364 16.368 16.372 16.376 16.38 16.384 16.388 16.392 16.396 16.4 16.404 16.408 16.412 16.416 16.42 16.424 16.428 16.432 16.436 16.44 16.444 16.448 16.452 16.456 16.46 16.464 16.468 16.472 16.476 16.48 16.484 16.488 16.492 16.496 16.5 16.504 16.508 16.512 16.516 16.52 16.524 16.528 16.532 16.536 16.54 16.544 16.548 16.552 16.556 16.56 16.564 16.568 16.572 16.576 16.58 16.584 16.588 16.592 16.596 16.6 16.604 16.608 16.612 16.616 16.62 16.624 16.628 16.632 16.636 16.64 16.644 16.648 16.652 16.656 16.66 16.664 16.668 16.672 16.676 16.68 16.684 16.688 16.692 16.696 16.7 16.704 16.708 16.712 16.716 16.72 16.724 16.728 16.732 16.736 16.74 16.744 16.748 16.752 16.756 16.76 16.764 16.768 16.772 16.776 16.78 16.784 16.788 16.792 16.796 16.8 16.804 16.808 16.812 16.816 16.82 16.824 16.828 16.832 16.836 16.84 16.844 16.848 16.852 16.856 16.86 16.864 16.868 16.872 16.876 16.88 16.884 16.888 16.892 16.896 16.9 16.904 16.908 16.912 16.916 16.92 16.924 16.928 16.932 16.936 16.94 16.944 16.948 16.952 16.956 16.96 16.964 16.968 16.972 16.976 16.98 16.984 16.988 16.992 16.996 17.0 17.004 17.008 17.012 17.016 17.02 17.024 17.028 17.032 17.036 17.04 17.044 17.048 17.052 17.056 17.06 17.064 17.068 17.072 17.076 17.08 17.084 17.088 17.092 17.096 17.1 17.104 17.108 17.112 17.116 17.12 17.124 17.128 17.132 17.136 17.14 17.144 17.148 17.152 17.156 17.16 17.164 17.168 17.172 17.176 17.18 17.184 17.188 17.192 17.196 17.2 17.204 17.208 17.212 17.216 17.22 17.224 17.228 17.232 17.236 17.24 17.244 17.248 17.252 17.256 17.26 17.264 17.268 17.272 17.276 17.28 17.284 17.288 17.292 17.296 17.3 17.304 17.308 17.312 17.316 17.32 17.324 17.328 17.332 17.336 17.34 17.344 17.348 17.352 17.356 17.36 17.364 17.368 17.372 17.376 17.38 17.384 17.388 17.392 17.396 17.4 17.404 17.408 17.412 17.416 17.42 17.424 17.428 17.432 17.436 17.44 17.444 17.448 17.452 17.456 17.46 17.464 17.468 17.472 17.476 17.48 17.484 17.488 17.492 17.496 17.5 17.504 17.508 17.512 17.516 17.52 17.524 17.528 17.532 17.536 17.54 17.544 17.548 17.552 17.556 17.56 17.564 17.568 17.572 17.576 17.58 17.584 17.588 17.592 17.596 17.6 17.604 17.608 17.612 17.616 17.62 17.624 17.628 17.632 17.636 17.64 17.644 17.648 17.652 17.656 17.66 17.664 17.668 17.672 17.676 17.68 17.684 17.688 17.692 17.696 17.7 17.704 17.708 17.712 17.716 17.72 17.724 17.728 17.732 17.736 17.74 17.744 17.748 17.752 17.756 17.76 17.764 17.768 17.772 17.776 17.78 17.784 17.788 17.792 17.796 17.8 17.804 17.808 17.812 17.816 17.82 17.824 17.828 17.832 17.836 17.84 17.844 17.848 17.852 17.856 17.86 17.864 17.868 17.872 17.876 17.88 17.884 17.888 17.892 17.896 17.9 17.904 17.908 17.912 17.916 17.92 17.924 17.928 17.932 17.936 17.94 17.944 17.948 17.952 17.956 17.96 17.964 17.968 17.972 17.976 17.98 17.984 17.988 17.992 17.996 18.0 18.004 18.008 18.012 18.016 18.02 18.024 18.028 18.032 18.036 18.04 18.044 18.048 18.052 18.056 18.06 18.064 18.068 18.072 18.076 18.08 18.084 18.088 18.092 18.096 18.1 18.104 18.108 18.112 18.116 18.12 18.124 18.128 18.132 18.136 18.14 18.144 18.148 18.152 18.156 18.16 18.164 18.168 18.172 18.176 18.18 18.184 18.188 18.192 18.196 18.2 18.204 18.208 18.212 18.216 18.22 18.224 18.228 18.232 18.236 18.24 18.244 18.248 18.252 18.256 18.26 18.264 18.268 18.272 18.276 18.28 18.284 18.288 18.292 18.296 18.3 18.304 18.308 18.312 18.316 18.32 18.324 18.328 18.332 18.336 18.34 18.344 18.348 18.352 18.356 18.36 18.364 18.368 18.372 18.376 18.38 18.384 18.388 18.392 18.396 18.4 18.404 18.408 18.412 18.416 18.42 18.424 18.428 18.432 18.436 18.44 18.444 18.448 18.452 18.456 18.46 18.464 18.468 18.472 18.476 18.48 18.484 18.488 18.492 18.496 18.5 18.504 18.508 18.512 18.516 18.52 18.524 18.528 18.532 18.536 18.54 18.544 18.548 18.552 18.556 18.56 18.564 18.568 18.572 18.576 18.58 18.584 18.588 18.592 18.596 18.6 18.604 18.608 18.612 18.616 18.62 18.624 18.628 18.632 18.636 18.64 18.644 18.648 18.652 18.656 18.66 18.664 18.668 18.672 18.676 18.68 18.684 18.688 18.692 18.696 18.7 18.704 18.708 18.712 18.716 18.72 18.724 18.728 18.732 18.736 18.74 18.744 18.748 18.752 18.756 18.76 18.764 18.768 18.772 18.776 18.78 18.784 18.788 18.792 18.796 18.8 18.804 18.808 18.812 18.816 18.82 18.824 18.828 18.832 18.836 18.84 18.844 18.848 18.852 18.856 18.86 18.864 18.868 18.872 18.876 18.88 18.884 18.888 18.892 18.896 18.9 18.904 18.908 18.912 18.916 18.92 18.924 18.928 18.932 18.936 18.94 18.944 18.948 18.952 18.956 18.96 18.964 18.968 18.972 18.976 18.98 18.984 18.988 18.992 18.996 19.0 19.004 19.008 19.012 19.016 19.02 19.024 19.028 19.032 19.036 19.04 19.044 19.048 19.052 19.056 19.06 19.064 19.068 19.072 19.076 19.08 19.084 19.088 19.092 19.096 19.1 19.104 19.108 19.112 19.116 19.12 19.124 19.128 19.132 19.136 19.14 19.144 19.148 19.152 19.156 19.16 19.164 19.168 19.172 19.176 19.18 19.184 19.188 19.192 19.196 19.2 19.204 19.208 19.212 19.216 19.22 19.224 19.228 19.232 19.236 19.24 19.244 19.248 19.252 19.256 19.26 19.264 19.268 19.272 19.276 19.28 19.284 19.288 19.292 19.296 19.3 19.304 19.308 19.312 19.316 19.32 19.324 19.328 19.332 19.336 19.34 19.344 19.348 19.352 19.356 19.36 19.364 19.368 19.372 19.376 19.38 19.384 19.388 19.392 19.396 19.4 19.404 19.408 19.412 19.416 19.42 19.424 19.428 19.432 19.436 19.44 19.444 19.448 19.452 19.456 19.46 19.464 19.468 19.472 19.476 19.48 19.484 19.488 19.492 19.496 19.5 19.504 19.508 19.512 19.516 19.52 19.524 19.528 19.532 19.536 19.54 19.544 19.548 19.552 19.556 19.56 19.564 19.568 19.572 19.576 19.58 19.584 19.588 19.592 19.596 19.6 19.604 19.608 19.612 19.616 19.62 19.624 19.628 19.632 19.636 19.64 19.644 19.648 19.652 19.656 19.66 19.664 19.668 19.672 19.676 19.68 19.684 19.688 19.692 19.696 19.7 19.704 19.708 19.712 19.716 19.72 19.724 19.728 19.732 19.736 19.74 19.744 19.748 19.752 19.756 19.76 19.764 19.768 19.772 19.776 19.78 19.784 19.788 19.792 19.796 19.8 19.804 19.808 19.812 19.816 19.82 19.824 19.828 19.832 19.836 19.84 19.844 19.848 19.852 19.856 19.86 19.864 19.868 19.872 19.876 19.88 19.884 19.888 19.892 19.896 19.9 19.904 19.908 19.912 19.916 19.92 19.924 19.928 19.932 19.936 19.94 19.944 19.948 19.952 19.956 19.96 19.964 19.968 19.972 19.976 19.98 19.984 19.988 19.992 19.996 20.0 20.004 20.008 20.012 20.016 20.02 20.024 20.028 20.032 20.036 20.04 20.044 20.048 20.052 20.056 20.06 20.064 20.068 20.072 20.076 20.08 20.084 20.088 20.092 20.096 20.1 20.104 20.108 20.112 20.116 20.12 20.124 20.128 20.132 20.136 20.14 20.144 20.148 20.152 20.156 20.16 20.164 20.168 20.172 20.176 20.18 20.184 20.188 20.192 20.196 20.2 20.204 20.208 20.212 20.216 20.22 20.224 20.228 20.232 20.236 20.24 20.244 20.248 20.252 20.256 20.26 20.264 20.268 20.272 20.276 20.28 20.284 20.288 20.292 20.296 20.3 20.304 20.308 20.312 20.316 20.32 20.324 20.328 20.332 20.336 20.34 20.344 20.348 20.352 20.356 20.36 20.364 20.368 20.372 20.376 20.38 20.384 20.388 20.392 20.396 20.4 20.404 20.408 20.412 20.416 20.42 20.424 20.428 20.432 20.436 20.44 20.444 20.448 20.452 20.456 20.46 20.464 20.468 20.472 20.476 20.48 20.484 20.488 20.492 20.496 20.5 20.504 20.508 20.512 20.516 20.52 20.524 20.528 20.532 20.536 20.54 20.544 20.548 20.552 20.556 20.56 20.564 20.568 20.572 20.576 20.58 20.584 20.588 20.592 20.596 20.6 20.604 20.608 20.612 20.616 20.62 20.624 20.628 20.632 20.636 20.64 20.644 20.648 20.652 20.656 20.66 20.664 20.668 20.672 20.676 20.68 20.684 20.688 20.692 20.696 20.7 20.704 20.708 20.712 20.716 20.72 20.724 20.728 20.732 20.736 20.74 20.744 20.748 20.752 20.756 20.76 20.764 20.768 20.772 20.776 20.78 20.784 20.788 20.792 20.796 20.8 20.804 20.808 20.812 20.816 20.82 20.824 20.828 20.832 20.836 20.84 20.844 20.848 20.852 20.856 20.86 20.864 20.868 20.872 20.876 20.88 20.884 20.888 20.892 20.896 20.9 20.904 20.908 20.912 20.916 20.92 20.924 20.928 20.932 20.936 20.94 20.944 20.948 20.952 20.956 20.96 20.964 20.968 20.972 20.976 20.98 20.984 20.988 20.992 20.996 21.0 21.004 21.008 21.012 21.016 21.02 21.024 21.028 21.032 21.036 21.04 21.044 21.048 21.052 21.056 21.06 21.064 21.068 21.072 21.076 21.08 21.084 21.088 21.092 21.096 21.1 21.104 21.108 21.112 21.116 21.12 21.124 21.128 21.132 21.136 21.14 21.144 21.148 21.152 21.156 21.16 21.164 21.168 21.172 21.176 21.18 21.184 21.188 21.192 21.196 21.2 21.204 21.208 21.212 21.216 21.22 21.224 21.228 21.232 21.236 21.24 21.244 21.248 21.252 21.256 21.26 21.264 21.268 21.272 21.276 21.28 21.284 21.288 21.292 21.296 21.3 21.304 21.308 21.312 21.316 21.32 21.324 21.328 21.332 21.336 21.34 21.344 21.348 21.352 21.356 21.36 21.364 21.368 21.372 21.376 21.38 21.384 21.388 21.392 21.396 21.4 21.404 21.408 21.412 21.416 21.42 21.424 21.428 21.432 21.436 21.44 21.444 21.448 21.452 21.456 21.46 21.464 21.468 21.472 21.476 21.48 21.484 21.488 21.492 21.496 21.5 21.504 21.508 21.512 21.516 21.52 21.524 21.528 21.532 21.536 21.54 21.544 21.548 21.552 21.556 21.56 21.564 21.568 21.572 21.576 21.58 21.584 21.588 21.592 21.596 21.6 21.604 21.608 21.612 21.616 21.62 21.624 21.628 21.632 21.636 21.64 21.644 21.648 21.652 21.656 21.66 21.664 21.668 21.672 21.676 21.68 21.684 21.688 21.692 21.696 21.7 21.704 21.708 21.712 21.716 21.72 21.724 21.728 21.732 21.736 21.74 21.744 21.748 21.752 21.756 21.76 21.764 21.768 21.772 21.776 21.78 21.784 21.788 21.792 21.796 21.8 21.804 21.808 21.812 21.816 21.82 21.824 21.828 21.832 21.836 21.84 21.844 21.848 21.852 21.856 21.86 21.864 21.868 21.872 21.876 21.88 21.884 21.888 21.892 21.896 21.9 21.904 21.908 21.912 21.916 21.92 21.924 21.928 21.932 21.936 21.94 21.944 21.948 21.952 21.956 21.96 21.964 21.968 21.972 21.976 21.98 21.984 21.988 21.992 21.996 22.0 22.004 22.008 22.012 22.016 22.02 22.024 22.028 22.032 22.036 22.04 22.044 22.048 22.052 22.056 22.06 22.064 22.068 22.072 22.076 22.08 22.084 22.088 22.092 22.096 22.1 22.104 22.108 22.112 22.116 22.12 22.124 22.128 22.132 22.136 22.14 22.144 22.148 22.152 22.156 22.16 22.164 22.168 22.172 22.176 22.18 22.184 22.188 22.192 22.196 22.2 22.204 22.208 22.212 22.216 22.22 22.224 22.228 22.232 22.236 22.24 22.244 22.248 22.252 22.256 22.26 22.264 22.268 22.272 22.276 22.28 22.284 22.288 22.292 22.296 22.3 22.304 22.308 22.312 22.316 22.32 22.324 22.328 22.332 22.336 22.34 22.344 22.348 22.352 22.356 22.36 22.364 22.368 22.372 22.376 22.38 22.384 22.388 22.392 22.396 22.4 22.404 22.408 22.412 22.416 22.42 22.424 22.428 22.432 22.436 22.44 22.444 22.448 22.452 22.456 22.46 22.464 22.468 22.472 22.476 22.48 22.484 22.488 22.492 22.496 22.5 22.504 22.508 22.512 22.516 22.52 22.524 22.528 22.532 22.536 22.54 22.544 22.548 22.552 22.556 22.56 22.564 22.568 22.572 22.576 22.58 22.584 22.588 22.592 22.596 22.6 22.604 22.608 22.612 22.616 22.62 22.624 22.628 22.632 22.636 22.64 22.644 22.648 22.652 22.656 22.66 22.664 22.668 22.672 22.676 22.68 22.684 22.688 22.692 22.696 22.7 22.704 22.708 22.712 22.716 22.72 22.724 22.728 22.732 22.736 22.74 22.744 22.748 22.752 22.756 22.76 22.764 22.768 22.772 22.776 22.78 22.784 22.788 22.792 22.796 22.8 22.804 22.808 22.812 22.816 22.82 22.824 22.828 22.832 22.836 22.84 22.844 22.848 22.852 22.856 22.86 22.864 22.868 22.872 22.876 22.88 22.884 22.888 22.892 22.896 22.9 22.904 22.908 22.912 22.916 22.92 22.924 22.928 22.932 22.936 22.94 22.944 22.948 22.952 22.956 22.96 22.964 22.968 22.972 22.976 22.98 22.984 22.988 22.992 22.996 23.0 23.004 23.008 23.012 23.016 23.02 23.024 23.028 23.032 23.036 23.04 23.044 23.048 23.052 23.056 23.06 23.064 23.068 23.072 23.076 23.08 23.084 23.088 23.092 23.096 23.1 23.104 23.108 23.112 23.116 23.12 23.124 23.128 23.132 23.136 23.14 23.144 23.148 23.152 23.156 23.16 23.164 23.168 23.172 23.176 23.18 23.184 23.188 23.192 23.196 23.2 23.204 23.208 23.212 23.216 23.22 23.224 23.228 23.232 23.236 23.24 23.244 23.248 23.252 23.256 23.26 23.264 23.268 23.272 23.276 23.28 23.284 23.288 23.292 23.296 23.3 23.304 23.308 23.312 23.316 23.32 23.324 23.328 23.332 23.336 23.34 23.344 23.348 23.352 23.356 23.36 23.364 23.368 23.372 23.376 23.38 23.384 23.388 23.392 23.396 23.4 23.404 23.408 23.412 23.416 23.42 23.424 23.428 23.432 23.436 23.44 23.444 23.448 23.452 23.456 23.46 23.464 23.468 23.472 23.476 23.48 23.484 23.488 23.492 23.496 23.5 23.504 23.508 23.512 23.516 23.52 23.524 23.528 23.532 23.536 23.54 23.544 23.548 23.552 23.556 23.56 23.564 23.568 23.572 23.576 23.58 23.584 23.588 23.592 23.596 23.6 23.604 23.608 23.612 23.616 23.62 23.624 23.628 23.632 23.636 23.64 23.644 23.648 23.652 23.656 23.66 23.664 23.668 23.672 23.676 23.68 23.684 23.688 23.692 23.696 23.7 23.704 23.708 23.712 23.716 23.72 23.724 23.728 23.732 23.736 23.74 23.744 23.748 23.752 23.756 23.76 23.764 23.768 23.772 23.776 23.78 23.784 23.788 23.792 23.796 23.8 23.804 23.808 23.812 23.816 23.82 23.824 23.828 23.832 23.836 23.84 23.844 23.848 23.852 23.856 23.86 23.864 23.868 23.872 23.876 23.88 23.884 23.888 23.892 23.896 23.9 23.904 23.908 23.912 23.916 23.92 23.924 23.928 23.932 23.936 23.94 23.944 23.948 23.952 23.956 23.96 23.964 23.968 23.972 23.976 23.98 23.984 23.988 23.992 23.996 24.0 24.004 24.008 24.012 24.016 24.02 24.024 24.028 24.032 24.036 24.04 24.044 24.048 24.052 24.056 24.06 24.064 24.068 24.072 24.076 24.08 24.084 24.088 24.092 24.096 24.1 24.104 24.108 24.112 24.116 24.12 24.124 24.128 24.132 24.136 24.14 24.144 24.148 24.152 24.156 24.16 24.164 24.168 24.172 24.176 24.18 24.184 24.188 24.192 24.196 24.2 24.204 24.208 24.212 24.216 24.22 24.224 24.228 24.232 24.236 24.24 24.244 24.248 24.252 24.256 24.26 24.264 24.268 24.272 24.276 24.28 24.284 24.288 24.292 24.296 24.3 24.304 24.308 24.312 24.316 24.32 24.324 24.328 24.332 24.336 24.34 24.344 24.348 24.352 24.356 24.36 24.364 24.368 24.372 24.376 24.38 24.384 24.388 24.392 24.396 24.4 24.404 24.408 24.412 24.416 24.42 24.424 24.428 24.432 24.436 24.44 24.444 24.448 24.452 24.456 24.46 24.464 24.468 24.472 24.476 24.48 24.484 24.488 24.492 24.496 24.5 24.504 24.508 24.512 24.516 24.52 24.524 24.528 24.532 24.536 24.54 24.544 24.548 24.552 24.556 24.56 24.564 24.568 24.572 24.576 24.58 24.584 24.588 24.592 24.596 24.6 24.604 24.608 24.612 24.616 24.62 24.624 24.628 24.632 24.636 24.64 24.644 24.648 24.652 24.656 24.66 24.664 24.668 24.672 24.676 24.68 24.684 24.688 24.692 24.696 24.7 24.704 24.708 24.712 24.716 24.72 24.724 24.728 24.732 24.736 24.74 24.744 24.748 24.752 24.756 24.76 24.764 24.768 24.772 24.776 24.78 24.784 24.788 24.792 24.796 24.8 24.804 24.808 24.812 24.816 24.82 24.824 24.828 24.832 24.836 24.84 24.844 24.848 24.852 24.856 24.86 24.864 24.868 24.872 24.876 24.88 24.884 24.888 24.892 24.896 24.9 24.904 24.908 24.912 24.916 24.92 24.924 24.928 24.932 24.936 24.94 24.944 24.948 24.952 24.956 24.96 24.964 24.968 24.972 24.976 24.98 24.984 24.988 24.992 24.996 25.0 25.004 25.008 25.012 25.016 25.02 25.024 25.028 25.032 25.036 25.04 25.044 25.048 25.052 25.056 25.06 25.064 25.068 25.072 25.076 25.08 25.084 25.088 25.092 25.096 25.1 25.104 25.108 25.112 25.116 25.12 25.124 25.128 25.132 25.136 25.14 25.144 25.148 25.152 25.156 25.16 25.164 25.168 25.172 25.176 25.18 25.184 25.188 25.192 25.196 25.2 25.204 25.208 25.212 25.216 25.22 25.224 25.228 25.232 25.236 25.24 25.244 25.248 25.252 25.256 25.26 25.264 25.268 25.272 25.276 25.28 25.284 25.288 25.292 25.296 25.3 25.304 25.308 25.312 25.316 25.32 25.324 25.328 25.332 25.336 25.34 25.344 25.348 25.352 25.356 25.36 25.364 25.368 25.372 25.376 25.38 25.384 25.388 25.392 25.396 25.4 25.404 25.408 25.412 25.416 25.42 25.424 25.428 25.432 25.436 25.44 25.444 25.448 25.452 25.456 25.46 25.464 25.468 25.472 25.476 25.48 25.484 25.488 25.492 25.496 25.5 25.504 25.508 25.512 25.516 25.52 25.524 25.528 25.532 25.536 25.54 25.544 25.548 25.552 25.556 25.56 25.564 25.568 25.572 25.576 25.58 25.584 25.588 25.592 25.596 25.6 25.604 25.608 25.612 25.616 25.62 25.624 25.628 25.632 25.636 25.64 25.644 25.648 25.652 25.656 25.66 25.664 25.668 25.672 25.676 25.68 25.684 25.688 25.692 25.696 25.7 25.704 25.708 25.712 25.716 25.72 25.724 25.728 25.732 25.736 25.74 25.744 25.748 25.752 25.756 25.76 25.764 25.768 25.772 25.776 25.78 25.784 25.788 25.792 25.796 25.8 25.804 25.808 25.812 25.816 25.82 25.824 25.828 25.832 25.836 25.84 25.844 25.848 25.852 25.856 25.86 25.864 25.868 25.872 25.876 25.88 25.884 25.888 25.892 25.896 25.9 25.904 25.908 25.912 25.916 25.92 25.924 25.928 25.932 25.936 25.94 25.944 25.948 25.952 25.956 25.96 25.964 25.968 25.972 25.976 25.98 25.984 25.988 25.992 25.996 26.0 26.004 26.008 26.012 26.016 26.02 26.024 26.028 26.032 26.036 26.04 26.044 26.048 26.052 26.056 26.06 26.064 26.068 26.072 26.076 26.08 26.084 26.088 26.092 26.096 26.1 26.104 26.108 26.112 26.116 26.12 26.124 26.128 26.132 26.136 26.14 26.144 26.148 26.152 26.156 26.16 26.164 26.168 26.172 26.176 26.18 26.184 26.188 26.192 26.196 26.2 26.204 26.208 26.212 26.216 26.22 26.224 26.228 26.232 26.236 26.24 26.244 26.248 26.252 26.256 26.26 26.264 26.268 26.272 26.276 26.28 26.284 26.288 26.292 26.296 26.3 26.304 26.308 26.312 26.316 26.32 26.324 26.328 26.332 26.336 26.34 26.344 26.348 26.352 26.356 26.36 26.364 26.368 26.372 26.376 26.38 26.384 26.388 26.392 26.396 26.4 26.404 26.408 26.412 26.416 26.42 26.424 26.428 26.432 26.436 26.44 26.444 26.448 26.452 26.456 26.46 26.464 26.468 26.472 26.476 26.48 26.484 26.488 26.492 26.496 26.5 26.504 26.508 26.512 26.516 26.52 26.524 26.528 26.532 26.536 26.54 26.544 26.548 26.552 26.556 26.56 26.564 26.568 26.572 26.576 26.58 26.584 26.588 26.592 26.596 26.6 26.604 26.608 26.612 26.616 26.62 26.624 26.628 26.632 26.636 26.64 26.644 26.648 26.652 26.656 26.66 26.664 26.668 26.672 26.676 26.68 26.684 26.688 26.692 26.696 26.7 26.704 26.708 26.712 26.716 26.72 26.724 26.728 26.732 26.736 26.74 26.744 26.748 26.752 26.756 26.76 26.764 26.768 26.772 26.776 26.78 26.784 26.788 26.792 26.796 26.8 26.804 26.808 26.812 26.816 26.82 26.824 26.828 26.832 26.836 26.84 26.844 26.848 26.852 26.856 26.86 26.864 26.868 26.872 26.876 26.88 26.884 26.888 26.892 26.896 26.9 26.904 26.908 26.912 26.916 26.92 26.924 26.928 26.932 26.936 26.94 26.944 26.948 26.952 26.956 26.96 26.964 26.968 26.972 26.976 26.98 26.984 26.988 26.992 26.996 27.0 27.004 27.008 27.012 27.016 27.02 27.024 27.028 27.032 27.036 27.04 27.044 27.048 27.052 27.056 27.06 27.064 27.068 27.072 27.076 27.08 27.084 27.088 27.092 27.096 27.1 27.104 27.108 27.112 27.116 27.12 27.124 27.128 27.132 27.136 27.14 27.144 27.148 27.152 27.156 27.16 27.164 27.168 27.172 27.176 27.18 27.184 27.188 27.192 27.196 27.2 27.204 27.208 27.212 27.216 27.22 27.224 27.228 27.232 27.236 27.24 27.244 27.248 27.252 27.256 27.26 27.264 27.268 27.272 27.276 27.28 27.284 27.288 27.292 27.296 27.3 27.304 27.308 27.312 27.316 27.32 27.324 27.328 27.332 27.336 27.34 27.344 27.348 27.352 27.356 27.36 27.364 27.368 27.372 27.376 27.38 27.384 27.388 27.392 27.396 27.4 27.404 27.408 27.412 27.416 27.42 27.424 27.428 27.432 27.436 27.44 27.444 27.448 27.452 27.456 27.46 27.464 27.468 27.472 27.476 27.48 27.484 27.488 27.492 27.496 27.5 27.504 27.508 27.512 27.516 27.52 27.524 27.528 27.532 27.536 27.54 27.544 27.548 27.552 27.556 27.56 27.564 27.568 27.572 27.576 27.58 27.584 27.588 27.592 27.596 27.6 27.604 27.608 27.612 27.616 27.62 27.624 27.628 27.632 27.636 27.64 27.644 27.648 27.652 27.656 27.66 27.664 27.668 27.672 27.676 27.68 27.684 27.688 27.692 27.696 27.7 27.704 27.708 27.712 27.716 27.72 27.724 27.728 27.732 27.736 27.74 27.744 27.748 27.752 27.756 27.76 27.764 27.768 27.772 27.776 27.78 27.784 27.788 27.792 27.796 27.8 27.804 27.808 27.812 27.816 27.82 27.824 27.828 27.832 27.836 27.84 27.844 27.848 27.852 27.856 27.86 27.864 27.868 27.872 27.876 27.88 27.884 27.888 27.892 27.896 27.9 27.904 27.908 27.912 27.916 27.92 27.924 27.928 27.932 27.936 27.94 27.944 27.948 27.952 27.956 27.96 27.964 27.968 27.972 27.976 27.98 27.984 27.988 27.992 27.996 28.0 28.004 28.008 28.012 28.016 28.02 28.024 28.028 28.032 28.036 28.04 28.044 28.048 28.052 28.056 28.06 28.064 28.068 28.072 28.076 28.08 28.084 28.088 28.092 28.096 28.1 28.104 28.108 28.112 28.116 28.12 28.124 28.128 28.132 28.136 28.14 28.144 28.148 28.152 28.156 28.16 28.164 28.168 28.172 28.176 28.18 28.184 28.188 28.192 28.196 28.2 28.204 28.208 28.212 28.216 28.22 28.224 28.228 28.232 28.236 28.24 28.244 28.248 28.252 28.256 28.26 28.264 28.268 28.272 28.276 28.28 28.284 28.288 28.292 28.296 28.3 28.304 28.308 28.312 28.316 28.32 28.324 28.328 28.332 28.336 28.34 28.344 28.348 28.352 28.356 28.36 28.364 28.368 28.372 28.376 28.38 28.384 28.388 28.392 28.396 28.4 28.404 28.408 28.412 28.416 28.42 28.424 28.428 28.432 28.436 28.44 28.444 28.448 28.452 28.456 28.46 28.464 28.468 28.472 28.476 28.48 28.484 28.488 28.492 28.496 28.5 28.504 28.508 28.512 28.516 28.52 28.524 28.528 28.532 28.536 28.54 28.544 28.548 28.552 28.556 28.56 28.564 28.568 28.572 28.576 28.58 28.584 28.588 28.592 28.596 28.6 28.604 28.608 28.612 28.616 28.62 28.624 28.628 28.632 28.636 28.64 28.644 28.648 28.652 28.656 28.66 28.664 28.668 28.672 28.676 28.68 28.684 28.688 28.692 28.696 28.7 28.704 28.708 28.712 28.716 28.72 28.724 28.728 28.732 28.736 28.74 28.744 28.748 28.752 28.756 28.76 28.764 28.768 28.772 28.776 28.78 28.784 28.788 28.792 28.796 28.8 28.804 28.808 28.812 28.816 28.82 28.824 28.828 28.832 28.836 28.84 28.844 28.848 28.852 28.856 28.86 28.864 28.868 28.872 28.876 28.88 28.884 28.888 28.892 28.896 28.9 28.904 28.908 28.912 28.916 28.92 28.924 28.928 28.932 28.936 28.94 28.944 28.948 28.952 28.956 28.96 28.964 28.968 28.972 28.976 28.98 28.984 28.988 28.992 28.996 29.0 29.004 29.008 29.012 29.016 29.02 29.024 29.028 29.032 29.036 29.04 29.044 29.048 29.052 29.056 29.06 29.064 29.068 29.072 29.076 29.08 29.084 29.088 29.092 29.096 29.1 29.104 29.108 29.112 29.116 29.12 29.124 29.128 29.132 29.136 29.14 29.144 29.148 29.152 29.156 29.16 29.164 29.168 29.172 29.176 29.18 29.184 29.188 29.192 29.196 29.2 29.204 29.208 29.212 29.216 29.22 29.224 29.228 29.232 29.236 29.24 29.244 29.248 29.252 29.256 29.26 29.264 29.268 29.272 29.276 29.28 29.284 29.288 29.292 29.296 29.3 29.304 29.308 29.312 29.316 29.32 29.324 29.328 29.332 29.336 29.34 29.344 29.348 29.352 29.356 29.36 29.364 29.368 29.372 29.376 29.38 29.384 29.388 29.392 29.396 29.4 29.404 29.408 29.412 29.416 29.42 29.424 29.428 29.432 29.436 29.44 29.444 29.448 29.452 29.456 29.46 29.464 29.468 29.472 29.476 29.48 29.484 29.488 29.492 29.496 29.5 29.504 29.508 29.512 29.516 29.52 29.524 29.528 29.532 29.536 29.54 29.544 29.548 29.552 29.556 29.56 29.564 29.568 29.572 29.576 29.58 29.584 29.588 29.592 29.596 29.6 29.604 29.608 29.612 29.616 29.62 29.624 29.628 29.632 29.636 29.64 29.644 29.648 29.652 29.656 29.66 29.664 29.668 29.672 29.676 29.68 29.684 29.688 29.692 29.696 29.7 29.704 29.708 29.712 29.716 29.72 29.724 29.728 29.732 29.736 29.74 29.744 29.748 29.752 29.756 29.76 29.764 29.768 29.772 29.776 29.78 29.784 29.788 29.792 29.796 29.8 29.804 29.808 29.812 29.816 29.82 29.824 29.828 29.832 29.836 29.84 29.844 29.848 29.852 29.856 29.86 29.864 29.868 29.872 29.876 29.88 29.884 29.888 29.892 29.896 29.9 29.904 29.908 29.912 29.916 29.92 29.924 29.928 29.932 29.936 29.94 29.944 29.948 29.952 29.956 29.96 29.964 29.968 29.972 29.976 29.98 29.984 29.988 29.992 29.996 30.0 30.004 30.008 30.012 30.016 30.02 30.024 30.028 30.032 30.036 30.04 30.044 30.048 30.052 30.056 30.06 30.064 30.068 30.072 30.076 30.08 30.084 30.088 30.092 30.096 30.1 30.104 30.108 30.112 30.116 30.12 30.124 30.128 30.132 30.136 30.14 30.144 30.148 30.152 30.156 30.16 30.164 30.168 30.172 30.176 30.18 30.184 30.188 30.192 30.196 30.2 30.204 30.208 30.212 30.216 30.22 30.224 30.228 30.232 30.236 30.24 30.244 30.248 30.252 30.256 30.26 30.264 30.268 30.272 30.276 30.28 30.284 30.288 30.292 30.296 30.3 30.304 30.308 30.312 30.316 30.32 30.324 30.328 30.332 30.336 30.34 30.344 30.348 30.352 30.356 30.36 30.364 30.368 30.372 30.376 30.38 30.384 30.388 30.392 30.396 30.4 30.404 30.408 30.412 30.416 30.42 30.424 30.428 30.432 30.436 30.44 30.444 30.448 30.452 30.456 30.46 30.464 30.468 30.472 30.476 30.48 30.484 30.488 30.492 30.496 30.5 30.504 30.508 30.512 30.516 30.52 30.524 30.528 30.532 30.536 30.54 30.544 30.548 30.552 30.556 30.56 30.564 30.568 30.572 30.576 30.58 30.584 30.588 30.592 30.596 30.6 30.604 30.608 30.612 30.616 30.62 30.624 30.628 30.632 30.636 30.64 30.644 30.648 30.652 30.656 30.66 30.664 30.668 30.672 30.676 30.68 30.684 30.688 30.692 30.696 30.7 30.704 30.708 30.712 30.716 30.72 30.724 30.728 30.732 30.736 30.74 30.744 30.748 30.752 30.756 30.76 30.764 30.768 30.772 30.776 30.78 30.784 30.788 30.792 30.796 30.8 30.804 30.808 30.812 30.816 30.82 30.824 30.828 30.832 30.836 30.84 30.844 30.848 30.852 30.856 30.86 30.864 30.868 30.872 30.876 30.88 30.884 30.888 30.892 30.896 30.9 30.904 30.908 30.912 30.916 30.92 30.924 30.928 30.932 30.936 30.94 30.944 30.948 30.952 30.956 30.96 30.964 30.968 30.972 30.976 30.98 30.984 30.988 30.992 30.996 31.0 31.004 31.008 31.012 31.016 31.02 31.024 31.028 31.032 31.036 31.04 31.044 31.048 31.052 31.056 31.06 31.064 31.068 31.072 31.076 31.08 31.084 31.088 31.092 31.096 31.1 31.104 31.108 31.112 31.116 31.12 31.124 31.128 31.132 31.136 31.14 31.144 31.148 31.152 31.156 31.16 31.164 31.168 31.172 31.176 31.18 31.184 31.188 31.192 31.196 31.2 31.204 31.208 31.212 31.216 31.22 31.224 31.228 31.232 31.236 31.24 31.244 31.248 31.252 31.256 31.26 31.264 31.268 31.272 31.276 31.28 31.284 31.288 31.292 31.296 31.3 31.304 31.308 31.312 31.316 31.32 31.324 31.328 31.332 31.336 31.34 31.344 31.348 31.352 31.356 31.36 31.364 31.368 31.372 31.376 31.38 31.384 31.388 31.392 31.396 31.4 31.404 31.408 31.412 31.416 31.42 31.424 31.428 31.432 31.436 31.44 31.444 31.448 31.452 31.456 31.46 31.464 31.468 31.472 31.476 31.48 31.484 31.488 31.492 31.496 31.5 31.504 31.508 31.512 31.516 31.52 31.524 31.528 31.532 31.536 31.54 31.544 31.548 31.552 31.556 31.56 31.564 31.568 31.572 31.576 31.58 31.584 31.588 31.592 31.596 31.6 31.604 31.608 31.612 31.616 31.62 31.624 31.628 31.632 31.636 31.64 31.644 31.648 31.652 31.656 31.66 31.664 31.668 31.672 31.676 31.68 31.684 31.688 31.692 31.696 31.7 31.704 31.708 31.712 31.716 31.72 31.724 31.728 31.732 31.736 31.74 31.744 31.748 31.752 31.756 31.76 31.764 31.768 31.772 31.776 31.78 31.784 31.788 31.792 31.796 31.8 31.804 31.808 31.812 31.816 31.82 31.824 31.828 31.832 31.836 31.84 31.844 31.848 31.852 31.856 31.86 31.864 31.868 31.872 31.876 31.88 31.884 31.888 31.892 31.896 31.9 31.904 31.908 31.912 31.916 31.92 31.924 31.928 31.932 31.936 31.94 31.944 31.948 31.952 31.956 31.96 31.964 31.968 31.972 31.976 31.98 31.984 31.988 31.992 31.996 32.0 32.004 32.008 32.012 32.016 32.02 32.024 32.028 32.032 32.036 32.04 32.044 32.048 32.052 32.056 32.06 32.064 32.068 32.072 32.076 32.08 32.084 32.088 32.092 32.096 32.1 32.104 32.108 32.112 32.116 32.12 32.124 32.128 32.132 32.136 32.14 32.144 32.148 32.152 32.156 32.16 32.164 32.168 32.172 32.176 32.18 32.184 32.188 32.192 32.196 32.2 32.204 32.208 32.212 32.216 32.22 32.224 32.228 32.232 32.236 32.24 32.244 32.248 32.252 32.256 32.26 32.264 32.268 32.272 32.276 32.28 32.284 32.288 32.292 32.296 32.3 32.304 32.308 32.312 32.316 32.32 32.324 32.328 32.332 32.336 32.34 32.344 32.348 32.352 32.356 32.36 32.364 32.368 32.372 32.376 32.38 32.384 32.388 32.392 32.396 32.4 32.404 32.408 32.412 32.416 32.42 32.424 32.428 32.432 32.436 32.44 32.444 32.448 32.452 32.456 32.46 32.464 32.468 32.472 32.476 32.48 32.484 32.488 32.492 32.496 32.5 32.504 32.508 32.512 32.516 32.52 32.524 32.528 32.532 32.536 32.54 32.544 32.548 32.552 32.556 32.56 32.564 32.568 32.572 32.576 32.58 32.584 32.588 32.592 32.596 32.6 32.604 32.608 32.612 32.616 32.62 32.624 32.628 32.632 32.636 32.64 32.644 32.648 32.652 32.656 32.66 32.664 32.668 32.672 32.676 32.68 32.684 32.688 32.692 32.696 32.7 32.704 32.708 32.712 32.716 32.72 32.724 32.728 32.732 32.736 32.74 32.744 32.748 32.752 32.756 32.76 32.764 32.768 32.772 32.776 32.78 32.784 32.788 32.792 32.796 32.8 32.804 32.808 32.812 32.816 32.82 32.824 32.828 32.832 32.836 32.84 32.844 32.848 32.852 32.856 32.86 32.864 32.868 32.872 32.876 32.88 32.884 32.888 32.892 32.896 32.9 32.904 32.908 32.912 32.916 32.92 32.924 32.928 32.932 32.936 32.94 32.944 32.948 32.952 32.956 32.96 32.964 32.968 32.972 32.976 32.98 32.984 32.988 32.992 32.996 33.0 33.004 33.008 33.012 33.016 33.02 33.024 33.028 33.032 33.036 33.04 33.044 33.048 33.052 33.056 33.06 33.064 33.068 33.072 33.076 33.08 33.084 33.088 33.092 33.096 33.1 33.104 33.108 33.112 33.116 33.12 33.124 33.128 33.132 33.136 33.14 33.144 33.148 33.152 33.156 33.16 33.164 33.168 33.172 33.176 33.18 33.184 33.188 33.192 33.196 33.2 33.204 33.208 33.212 33.216 33.22 33.224 33.228 33.232 33.236 33.24 33.244 33.248 33.252 33.256 33.26 33.264 33.268 33.272 33.276 33.28 33.284 33.288 33.292 33.296 33.3 33.304 33.308 33.312 33.316 33.32 33.324 33.328 33.332 33.336 33.34 33.344 33.348 33.352 33.356 33.36 33.364 33.368 33.372 33.376 33.38 33.384 33.388 33.392 33.396 33.4 33.404 33.408 33.412 33.416 33.42 33.424 33.428 33.432 33.436 33.44 33.444 33.448 33.452 33.456 33.46 33.464 33.468 33.472 33.476 33.48 33.484 33.488 33.492 33.496 33.5 33.504 33.508 33.512 33.516 33.52 33.524 33.528 33.532 33.536 33.54 33.544 33.548 33.552 33.556 33.56 33.564 33.568 33.572 33.576 33.58 33.584 33.588 33.592 33.596 33.6 33.604 33.608 33.612 33.616 33.62 33.624 33.628 33.632 33.636 33.64 33.644 33.648 33.652 33.656 33.66 33.664 33.668 33.672 33.676 33.68 33.684 33.688 33.692 33.696 33.7 33.704 33.708 33.712 33.716 33.72 33.724 33.728 33.732 33.736 33.74 33.744 33.748 33.752 33.756 33.76 33.764 33.768 33.772 33.776 33.78 33.784 33.788 33.792 33.796 33.8 33.804 33.808 33.812 33.816 33.82 33.824 33.828 33.832 33.836 33.84 33.844 33.848 33.852 33.856 33.86 33.864 33.868 33.872 33.876 33.88 33.884 33.888 33.892 33.896 33.9 33.904 33.908 33.912 33.916 33.92 33.924 33.928 33.932 33.936 33.94 33.944 33.948 33.952 33.956 33.96 33.964 33.968 33.972 33.976 33.98 33.984 33.988 33.992 33.996 34.0 34.004 34.008 34.012 34.016 34.02 34.024 34.028 34.032 34.036 34.04 34.044 34.048 34.052 34.056 34.06 34.064 34.068 34.072 34.076 34.08 34.084 34.088 34.092 34.096 34.1 34.104 34.108 34.112 34.116 34.12 34.124 34.128 34.132 34.136 34.14 34.144 34.148 34.152 34.156 34.16 34.164 34.168 34.172 34.176 34.18 34.184 34.188 34.192 34.196 34.2 34.204 34.208 34.212 34.216 34.22 34.224 34.228 34.232 34.236 34.24 34.244 34.248 34.252 34.256 34.26 34.264 34.268 34.272 34.276 34.28 34.284 34.288 34.292 34.296 34.3 34.304 34.308 34.312 34.316 34.32 34.324 34.328 34.332 34.336 34.34 34.344 34.348 34.352 34.356 34.36 34.364 34.368 34.372 34.376 34.38 34.384 34.388 34.392 34.396 34.4 34.404 34.408 34.412 34.416 34.42 34.424 34.428 34.432 34.436 34.44 34.444 34.448 34.452 34.456 34.46 34.464 34.468 34.472 34.476 34.48 34.484 34.488 34.492 34.496 34.5 34.504 34.508 34.512 34.516 34.52 34.524 34.528 34.532 34.536 34.54 34.544 34.548 34.552 34.556 34.56 34.564 34.568 34.572 34.576 34.58 34.584 34.588 34.592 34.596 34.6 34.604 34.608 34.612 34.616 34.62 34.624 34.628 34.632 34.636 34.64 34.644 34.648 34.652 34.656 34.66 34.664 34.668 34.672 34.676 34.68 34.684 34.688 34.692 34.696 34.7 34.704 34.708 34.712 34.716 34.72 34.724 34.728 34.732 34.736 34.74 34.744 34.748 34.752 34.756 34.76 34.764 34.768 34.772 34.776 34.78 34.784 34.788 34.792 34.796 34.8 34.804 34.808 34.812 34.816 34.82 34.824 34.828 34.832 34.836 34.84 34.844 34.848 34.852 34.856 34.86 34.864 34.868 34.872 34.876 34.88 34.884 34.888 34.892 34.896 34.9 34.904 34.908 34.912 34.916 34.92 34.924 34.928 34.932 34.936 34.94 34.944 34.948 34.952 34.956 34.96 34.964 34.968 34.972 34.976 34.98 34.984 34.988 34.992 34.996 35.0 35.004 35.008 35.012 35.016 35.02 35.024 35.028 35.032 35.036 35.04 35.044 35.048 35.052 35.056 35.06 35.064 35.068 35.072 35.076 35.08 35.084 35.088 35.092 35.096 35.1 35.104 35.108 35.112 35.116 35.12 35.124 35.128 35.132 35.136 35.14 35.144 35.148 35.152 35.156 35.16 35.164 35.168 35.172 35.176 35.18 35.184 35.188 35.192 35.196 35.2 35.204 35.208 35.212 35.216 35.22 35.224 35.228 35.232 35.236 35.24 35.244 35.248 35.252 35.256 35.26 35.264 35.268 35.272 35.276 35.28 35.284 35.288 35.292 35.296 35.3 35.304 35.308 35.312 35.316 35.32 35.324 35.328 35.332 35.336 35.34 35.344 35.348 35.352 35.356 35.36 35.364 35.368 35.372 35.376 35.38 35.384 35.388 35.392 35.396 35.4 35.404 35.408 35.412 35.416 35.42 35.424 35.428 35.432 35.436 35.44 35.444 35.448 35.452 35.456 35.46 35.464 35.468 35.472 35.476 35.48 35.484 35.488 35.492 35.496 35.5 35.504 35.508 35.512 35.516 35.52 35.524 35.528 35.532 35.536 35.54 35.544 35.548 35.552 35.556 35.56 35.564 35.568 35.572 35.576 35.58 35.584 35.588 35.592 35.596 35.6 35.604 35.608 35.612 35.616 35.62 35.624 35.628 35.632 35.636 35.64 35.644 35.648 35.652 35.656 35.66 35.664 35.668 35.672 35.676 35.68 35.684 35.688 35.692 35.696 35.7 35.704 35.708 35.712 35.716 35.72 35.724 35.728 35.732 35.736 35.74 35.744 35.748 35.752 35.756 35.76 35.764 35.768 35.772 35.776 35.78 35.784 35.788 35.792 35.796 35.8 35.804 35.808 35.812 35.816 35.82 35.824 35.828 35.832 35.836 35.84 35.844 35.848 35.852 35.856 35.86 35.864 35.868 35.872 35.876 35.88 35.884 35.888 35.892 35.896 35.9 35.904 35.908 35.912 35.916 35.92 35.924 35.928 35.932 35.936 35.94 35.944 35.948 35.952 35.956 35.96 35.964 35.968 35.972 35.976 35.98 35.984 35.988 35.992 35.996 36.0 36.004 36.008 36.012 36.016 36.02 36.024 36.028 36.032 36.036 36.04 36.044 36.048 36.052 36.056 36.06 36.064 36.068 36.072 36.076 36.08 36.084 36.088 36.092 36.096 36.1 36.104 36.108 36.112 36.116 36.12 36.124 36.128 36.132 36.136 36.14 36.144 36.148 36.152 36.156 36.16 36.164 36.168 36.172 36.176 36.18 36.184 36.188 36.192 36.196 36.2 36.204 36.208 36.212 36.216 36.22 36.224 36.228 36.232 36.236 36.24 36.244 36.248 36.252 36.256 36.26 36.264 36.268 36.272 36.276 36.28 36.284 36.288 36.292 36.296 36.3 36.304 36.308 36.312 36.316 36.32 36.324 36.328 36.332 36.336 36.34 36.344 36.348 36.352 36.356 36.36 36.364 36.368 36.372 36.376 36.38 36.384 36.388 36.392 36.396 36.4 36.404 36.408 36.412 36.416 36.42 36.424 36.428 36.432 36.436 36.44 36.444 36.448 36.452 36.456 36.46 36.464 36.468 36.472 36.476 36.48 36.484 36.488 36.492 36.496 36.5 36.504 36.508 36.512 36.516 36.52 36.524 36.528 36.532 36.536 36.54 36.544 36.548 36.552 36.556 36.56 36.564 36.568 36.572 36.576 36.58 36.584 36.588 36.592 36.596 36.6 36.604 36.608 36.612 36.616 36.62 36.624 36.628 36.632 36.636 36.64 36.644 36.648 36.652 36.656 36.66 36.664 36.668 36.672 36.676 36.68 36.684 36.688 36.692 36.696 36.7 36.704 36.708 36.712 36.716 36.72 36.724 36.728 36.732 36.736 36.74 36.744 36.748 36.752 36.756 36.76 36.764 36.768 36.772 36.776 36.78 36.784 36.788 36.792 36.796 36.8 36.804 36.808 36.812 36.816 36.82 36.824 36.828 36.832 36.836 36.84 36.844 36.848 36.852 36.856 36.86 36.864 36.868 36.872 36.876 36.88 36.884 36.888 36.892 36.896 36.9 36.904 36.908 36.912 36.916 36.92 36.924 36.928 36.932 36.936 36.94 36.944 36.948 36.952 36.956 36.96 36.964 36.968 36.972 36.976 36.98 36.984 36.988 36.992 36.996 37.0 37.004 37.008 37.012 37.016 37.02 37.024 37.028 37.032 37.036 37.04 37.044 37.048 37.052 37.056 37.06 37.064 37.068 37.072 37.076 37.08 37.084 37.088 37.092 37.096 37.1 37.104 37.108 37.112 37.116 37.12 37.124 37.128 37.132 37.136 37.14 37.144 37.148 37.152 37.156 37.16 37.164 37.168 37.172 37.176 37.18 37.184 37.188 37.192 37.196 37.2 37.204 37.208 37.212 37.216 37.22 37.224 37.228 37.232 37.236 37.24 37.244 37.248 37.252 37.256 37.26 37.264 37.268 37.272 37.276 37.28 37.284 37.288 37.292 37.296 37.3 37.304 37.308 37.312 37.316 37.32 37.324 37.328 37.332 37.336 37.34 37.344 37.348 37.352 37.356 37.36 37.364 37.368 37.372 37.376 37.38 37.384 37.388 37.392 37.396 37.4 37.404 37.408 37.412 37.416 37.42 37.424 37.428 37.432 37.436 37.44 37.444 37.448 37.452 37.456 37.46 37.464 37.468 37.472 37.476 37.48 37.484 37.488 37.492 37.496 37.5 37.504 37.508 37.512 37.516 37.52 37.524 37.528 37.532 37.536 37.54 37.544 37.548 37.552 37.556 37.56 37.564 37.568 37.572 37.576 37.58 37.584 37.588 37.592 37.596 37.6 37.604 37.608 37.612 37.616 37.62 37.624 37.628 37.632 37.636 37.64 37.644 37.648 37.652 37.656 37.66 37.664 37.668 37.672 37.676 37.68 37.684 37.688 37.692 37.696 37.7 37.704 37.708 37.712 37.716 37.72 37.724 37.728 37.732 37.736 37.74 37.744 37.748 37.752 37.756 37.76 37.764 37.768 37.772 37.776 37.78 37.784 37.788 37.792 37.796 37.8 37.804 37.808 37.812 37.816 37.82 37.824 37.828 37.832 37.836 37.84 37.844 37.848 37.852 37.856 37.86 37.864 37.868 37.872 37.876 37.88 37.884 37.888 37.892 37.896 37.9 37.904 37.908 37.912 37.916 37.92 37.924 37.928 37.932 37.936 37.94 37.944 37.948 37.952 37.956 37.96 37.964 37.968 37.972 37.976 37.98 37.984 37.988 37.992 37.996 38.0 38.004 38.008 38.012 38.016 38.02 38.024 38.028 38.032 38.036 38.04 38.044 38.048 38.052 38.056 38.06 38.064 38.068 38.072 38.076 38.08 38.084 38.088 38.092 38.096 38.1 38.104 38.108 38.112 38.116 38.12 38.124 38.128 38.132 38.136 38.14 38.144 38.148 38.152 38.156 38.16 38.164 38.168 38.172 38.176 38.18 38.184 38.188 38.192 38.196 38.2 38.204 38.208 38.212 38.216 38.22 38.224 38.228 38.232 38.236 38.24 38.244 38.248 38.252 38.256 38.26 38.264 38.268 38.272 38.276 38.28 38.284 38.288 38.292 38.296 38.3 38.304 38.308 38.312 38.316 38.32 38.324 38.328 38.332 38.336 38.34 38.344 38.348 38.352 38.356 38.36 38.364 38.368 38.372 38.376 38.38 38.384 38.388 38.392 38.396 38.4 38.404 38.408 38.412 38.416 38.42 38.424 38.428 38.432 38.436 38.44 38.444 38.448 38.452 38.456 38.46 38.464 38.468 38.472 38.476 38.48 38.484 38.488 38.492 38.496 38.5 38.504 38.508 38.512 38.516 38.52 38.524 38.528 38.532 38.536 38.54 38.544 38.548 38.552 38.556 38.56 38.564 38.568 38.572 38.576 38.58 38.584 38.588 38.592 38.596 38.6 38.604 38.608 38.612 38.616 38.62 38.624 38.628 38.632 38.636 38.64 38.644 38.648 38.652 38.656 38.66 38.664 38.668 38.672 38.676 38.68 38.684 38.688 38.692 38.696 38.7 38.704 38.708 38.712 38.716 38.72 38.724 38.728 38.732 38.736 38.74 38.744 38.748 38.752 38.756 38.76 38.764 38.768 38.772 38.776 38.78 38.784 38.788 38.792 38.796 38.8 38.804 38.808 38.812 38.816 38.82 38.824 38.828 38.832 38.836 38.84 38.844 38.848 38.852 38.856 38.86 38.864 38.868 38.872 38.876 38.88 38.884 38.888 38.892 38.896 38.9 38.904 38.908 38.912 38.916 38.92 38.924 38.928 38.932 38.936 38.94 38.944 38.948 38.952 38.956 38.96 38.964 38.968 38.972 38.976 38.98 38.984 38.988 38.992 38.996 39.0 39.004 39.008 39.012 39.016 39.02 39.024 39.028 39.032 39.036 39.04 39.044 39.048 39.052 39.056 39.06 39.064 39.068 39.072 39.076 39.08 39.084 39.088 39.092 39.096 39.1 39.104 39.108 39.112 39.116 39.12 39.124 39.128 39.132 39.136 39.14 39.144 39.148 39.152 39.156 39.16 39.164 39.168 39.172 39.176 39.18 39.184 39.188 39.192 39.196 39.2 39.204 39.208 39.212 39.216 39.22 39.224 39.228 39.232 39.236 39.24 39.244 39.248 39.252 39.256 39.26 39.264 39.268 39.272 39.276 39.28 39.284 39.288 39.292 39.296 39.3 39.304 39.308 39.312 39.316 39.32 39.324 39.328 39.332 39.336 39.34 39.344 39.348 39.352 39.356 39.36 39.364 39.368 39.372 39.376 39.38 39.384 39.388 39.392 39.396 39.4 39.404 39.408 39.412 39.416 39.42 39.424 39.428 39.432 39.436 39.44 39.444 39.448 39.452 39.456 39.46 39.464 39.468 39.472 39.476 39.48 39.484 39.488 39.492 39.496 39.5 39.504 39.508 39.512 39.516 39.52 39.524 39.528 39.532 39.536 39.54 39.544 39.548 39.552 39.556 39.56 39.564 39.568 39.572 39.576 39.58 39.584 39.588 39.592 39.596 39.6 39.604 39.608 39.612 39.616 39.62 39.624 39.628 39.632 39.636 39.64 39.644 39.648 39.652 39.656 39.66 39.664 39.668 39.672 39.676 39.68 39.684 39.688 39.692 39.696 39.7 39.704 39.708 39.712 39.716 39.72 39.724 39.728 39.732 39.736 39.74 39.744 39.748 39.752 39.756 39.76 39.764 39.768 39.772 39.776 39.78 39.784 39.788 39.792 39.796 39.8 39.804 39.808 39.812 39.816 39.82 39.824 39.828 39.832 39.836 39.84 39.844 39.848 39.852 39.856 39.86 39.864 39.868 39.872 39.876 39.88 39.884 39.888 39.892 39.896 39.9 39.904 39.908 39.912 39.916 39.92 39.924 39.928 39.932 39.936 39.94 39.944 39.948 39.952 39.956 39.96 39.964 39.968 39.972 39.976 39.98 39.984 39.988 39.992 39.996 40.0 40.004}

# Process ======================================
#  ======================================

pattern Plain 1 1 {
	if {($pid == 0)} { load 2 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 4 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 6 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 8 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 10 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 12 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 14 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 16 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 18 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 20 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 22 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 24 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 26 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 28 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 30 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 32 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 33 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 34 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 35 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 36 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 37 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 38 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 39 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 40 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 41 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 42 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 43 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 44 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 45 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 46 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 47 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 48 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 49 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 50 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 51 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 52 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 53 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 54 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 55 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 56 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 57 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 58 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 59 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 60 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 61 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 62 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 63 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 64 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 65 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 66 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 67 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 68 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 69 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 70 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 71 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 72 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 73 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 74 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 75 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 76 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 77 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 78 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 79 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 80 0.0 0.0 -153.28125 0.0 0.0 0.0 }
	if {($pid == 0)} { load 81 0.0 0.0 -122.625 0.0 0.0 0.0 }
	if {($pid == 0)} { load 82 0.0 0.0 -122.625 0.0 0.0 0.0 }
	if {($pid == 0)} { load 83 0.0 0.0 -122.625 0.0 0.0 0.0 }
	if {($pid == 0)} { load 84 0.0 0.0 -122.625 0.0 0.0 0.0 }
	if {($pid == 0)} { load 85 0.0 0.0 -122.625 0.0 0.0 0.0 }
	if {($pid == 0)} { load 86 0.0 0.0 -122.625 0.0 0.0 0.0 }
	if {($pid == 0)} { load 87 0.0 0.0 -122.625 0.0 0.0 0.0 }
	if {($pid == 0)} { load 88 0.0 0.0 -122.625 0.0 0.0 0.0 }
	if {($pid == 0)} { load 89 0.0 0.0 -122.625 0.0 0.0 0.0 }
	if {($pid == 0)} { load 90 0.0 0.0 -122.625 0.0 0.0 0.0 }
	if {($pid == 0)} { load 91 0.0 0.0 -122.625 0.0 0.0 0.0 }
	if {($pid == 0)} { load 92 0.0 0.0 -122.625 0.0 0.0 0.0 }
	if {($pid == 0)} { load 93 0.0 0.0 -122.625 0.0 0.0 0.0 }
	if {($pid == 0)} { load 94 0.0 0.0 -122.625 0.0 0.0 0.0 }
	if {($pid == 0)} { load 95 0.0 0.0 -122.625 0.0 0.0 0.0 }
	if {($pid == 0)} { load 96 0.0 0.0 -122.625 0.0 0.0 0.0 }
}


#  ======================================

if {$pid == 0} {puts [string repeat "=" 120] }
if {$pid == 0} {puts "Starting analysis : gravity"}
if {$pid == 0} {puts [string repeat "=" 120] }
constraints Transformation
numberer RCM
system BandGeneral
test EnergyIncr 1e-08 30 0
algorithm Newton
integrator LoadControl 0 1 0 0
analysis Static
set FemoraAnalysisStep 0
set FemoraAnalysisTotal 1
set FemoraProgressStride [expr {max(1, int(ceil(double($FemoraAnalysisTotal) / 1000.0)))}]
if {$pid == 0} {puts "FEMORA_PROGRESS|START|gravity|$FemoraAnalysisTotal|step|0"; flush stdout}
while {$FemoraAnalysisStep < $FemoraAnalysisTotal} {
	set Ok [analyze 1]
	set FemoraRetry 0
	while {$Ok != 0 && $FemoraRetry < 10} {
		incr FemoraRetry
		if {$pid == 0} {puts "FEMORA_PROGRESS|RETRY|gravity|$FemoraRetry|10"; flush stdout}
		set Ok [analyze 1]
	}
	if {$Ok != 0} {
		if {$pid == 0} {puts stderr "FEMORA_PROGRESS|ERROR|gravity|[expr {$FemoraAnalysisStep + 1}]|$Ok"; flush stderr}
		error "Femora analysis 'gravity' failed at step [expr {$FemoraAnalysisStep + 1}] with code $Ok"
	}
	incr FemoraAnalysisStep
	if {$pid == 0 && (($FemoraAnalysisStep % $FemoraProgressStride) == 0 || $FemoraAnalysisStep == $FemoraAnalysisTotal)} {
		puts "FEMORA_PROGRESS|UPDATE|gravity|$FemoraAnalysisStep|$FemoraAnalysisTotal|step"
		flush stdout
	}
}
wipeAnalysis


#  ======================================

loadConst


#  ======================================

setTime 0


#  ======================================

pattern UniformExcitation 2 1 -accel 2


#  ======================================

rayleigh 0.4544712913108444 0 0 0


#  ======================================

if {$pid == 0} {
	recorder vtkhdf results/response$pid.vtkhdf -dT 0.01 disp vel accel force3D localForce3D -region 1
}


#  ======================================

if {$pid == 0} {puts [string repeat "=" 120] }
if {$pid == 0} {puts "Starting analysis : earthquake"}
if {$pid == 0} {puts [string repeat "=" 120] }
constraints Transformation
numberer RCM
system BandGeneral
test NormDispIncr 1e-08 30 0 2
algorithm Newton
integrator Newmark 0.5 0.25
analysis Transient
initialize
proc FemoraAnalyzeTransientStep {dt level} {
	global pid
	set Ok [analyze 1 $dt]
	set FemoraRetry 0
	while {$Ok != 0 && $FemoraRetry < 1} {
		incr FemoraRetry
		if {$pid == 0} {puts "FEMORA_PROGRESS|RETRY|earthquake|$FemoraRetry|1|$dt"; flush stdout}
		set Ok [analyze 1 $dt]
	}
	if {$Ok == 0} {return 0}
	if {$level >= 3} {return $Ok}
	set FemoraSubstepDt [expr {$dt / double(2)}]
	for {set FemoraSubstep 0} {$FemoraSubstep < 2} {incr FemoraSubstep} {
		set Ok [FemoraAnalyzeTransientStep $FemoraSubstepDt [expr {$level + 1}]]
		if {$Ok != 0} {return $Ok}
	}
	return 0
}
set FemoraAnalysisStep 0
set FemoraAnalysisTotal [expr {max(1, int(ceil((10.01 - [getTime]) / 0.01)))}]
set FemoraProgressStride [expr {max(1, int(ceil(double($FemoraAnalysisTotal) / 1000.0)))}]
if {$pid == 0} {puts "FEMORA_PROGRESS|START|earthquake|10.01|s|[getTime]"; flush stdout}
while {[getTime] < 10.010000} {
	set Ok [FemoraAnalyzeTransientStep 0.01 0]
	if {$Ok != 0} {
		if {$pid == 0} {puts stderr "FEMORA_PROGRESS|ERROR|earthquake|[expr {$FemoraAnalysisStep + 1}]|$Ok"; flush stderr}
		error "Femora analysis 'earthquake' failed at step [expr {$FemoraAnalysisStep + 1}] with code $Ok"
	}
	incr FemoraAnalysisStep
	if {$pid == 0 && (($FemoraAnalysisStep % $FemoraProgressStride) == 0 || $FemoraAnalysisStep == $FemoraAnalysisTotal)} {
		puts "FEMORA_PROGRESS|UPDATE|earthquake|[getTime]|10.01|s"
		flush stdout
	}
}
wipeAnalysis


#  ======================================

remove recorders



exit
