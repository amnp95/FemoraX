# PML3DVISCOUS (element PML): the Box mesh type stretches nothing.
#
# With the Box mesh type the element compares its centre with the box to find which side face,
# edge or corner of the layer it belongs to, and so in which directions it absorbs. The centre is
# computed in a block that is commented out (PML3DVISCOUS.cpp, OPS_PML3DVISCOUS, lines 307-327,
# "THIS SHOULD BE DONE IN setDomain()"), so every element is classified with the centre (0, 0, 0).
# For a box centred at x = y = 0 with its top at z = 0 (how Femora writes it) the origin lies in
# the box: every element gets a normal of zero and is not stretched at all.
#
# One element of the layer beside the +x face of a 4 x 4 x 4 m box, defined three times on three
# sets of nodes at the same place: with Box; with General and the reference point and normal the
# Box rule should give it (the point (2, 0, 0) on the face, the normal +x); with Box and
# -alphabeta 0 0 (no stretching). The bottom nodes are fixed, a pulse pushes a top corner in x,
# and 20 Newmark steps follow. Box must give the General element's motion; it gives the
# unstretched element's, to rounding (1e-15).
# Found while porting PML3DVISCOUS to FemoraX; OpenSees commit
# 955ceb0a55f7b5764856ea82fc9a9cc7f07a1eea.

wipe
model basic -ndm 3 -ndf 9
nDMaterial ElasticIsotropic 1 2.0e8 0.25 2000.0

set box {0.0 0.0 0.0 4.0 4.0 4.0}
set variants [list \
  [concat "Box" $box -Newmark 0.5 0.25 [expr {1.0/12}] [expr {1.0/48}] -m 2 -R 1.0e-8] \
  [list "General" 2.0 0.0 0.0 1.0 0.0 0.0 -Newmark 0.5 0.25 [expr {1.0/12}] [expr {1.0/48}] -m 2 -R 1.0e-8] \
  [concat "Box" $box -Newmark 0.5 0.25 [expr {1.0/12}] [expr {1.0/48}] -alphabeta 0.0 0.0]]

# The element: x in [2, 3], y in [-0.5, 0.5], z in [-1, 0]; its centre (2.5, 0, -0.5) is beside
# the box's +x face, within the box's y and z extents.
set loaded {}
for {set v 0} {$v < 3} {incr v} {
  set base [expr {10 * $v}]
  set k 1
  foreach z {-1.0 0.0} {
    foreach {x y} {2.0 -0.5 3.0 -0.5 3.0 0.5 2.0 0.5} {
      node [expr {$base + $k}] $x $y $z
      incr k
    }
  }
  for {set n 1} {$n <= 4} {incr n} { fix [expr {$base + $n}] 1 1 1 1 1 1 1 1 1 }
  set nodes {}
  for {set n 1} {$n <= 8} {incr n} { lappend nodes [expr {$base + $n}] }
  eval element PML [expr {$v + 1}] $nodes 1 1.0 [lindex $variants $v]
  lappend loaded [expr {$base + 7}]
}

timeSeries Path 1 -dt 0.001 -values {0.0 1.0 1.0 0.0}
pattern Plain 1 1 {
  foreach n $loaded { load $n 1.0e5 0.0 0.0 0.0 0.0 0.0 0.0 0.0 0.0 }
}

constraints Plain
numberer Plain
system FullGeneral
test NormDispIncr 1.0e-14 10
algorithm Linear
integrator Newmark 0.5 0.25
analysis Transient
analyze 20 0.001

set box_x [nodeDisp [lindex $loaded 0] 1]
set general_x [nodeDisp [lindex $loaded 1] 1]
set none_x [nodeDisp [lindex $loaded 2] 1]
puts [format "loaded corner, x displacement: Box %.17g  General %.17g  no stretching %.17g" $box_x $general_x $none_x]
proc same {a b} { expr {abs($a - $b) <= 1.0e-12 * abs($b)} }
if {[same $box_x $general_x]} {
  puts "correct"
} elseif {[same $box_x $none_x]} {
  puts "WRONG: the Box element moves as the unstretched one, not as the General element it should equal"
} else {
  puts "WRONG: the Box element matches neither"
}
