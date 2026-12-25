# ASDShellQ4 -noeas: an element's stiffness depends on the element computed before it.
#
# ASDShellQ4::calculateAll forms the drilling matrix at the element's centre, Bd0, before its loop over the integration
# points (ASDShellQ4.cpp, line 1957). Without the enhanced strains (-noeas) that matrix takes the derivatives
# dN * jac.invJ, but jac, one object shared by every element, is calculated in the loop (line 1971): at line 1957 it still
# holds the last integration point of whichever element was computed before. With the default options the area-coordinate
# gradients replace those derivatives and nothing is wrong.
#
# One distorted element, held at two nodes and loaded by moments about its normal; once alone and once with a second element
# of another shape that shares no node with it and is held at every node. The two answers must be the same.
# Suggested fix: jac.calculate(reference_cs, dN) at the centre before computeBdrilling.
# Found while porting the element to FemoraX; OpenSees commit 7c26b36b711664930be16e585a7daa82d6a5a918.

proc run {other args} {
  wipe
  model basic -ndm 3 -ndf 6
  node 1 0 0 0; node 2 1.3 0.2 0; node 3 1.1 1.4 0; node 4 -0.2 0.9 0
  foreach n {1 2} {fix $n 1 1 1 1 1 1}
  section ElasticMembranePlateSection 1 3.0e7 0.2 0.2 2.4
  if {$other} {
    node 11 10 0 0; node 12 13 0 0; node 13 13 0.5 0; node 14 10 0.7 0
    foreach n {11 12 13 14} {fix $n 1 1 1 1 1 1}
    element ASDShellQ4 1 11 12 13 14 1 {*}$args
  }
  element ASDShellQ4 2 1 2 3 4 1 {*}$args
  timeSeries Linear 1
  pattern Plain 1 1 {load 3 0 0 0 0 0 1.0; load 4 0 0 0 0 0 0.5}
  system BandGeneral; numberer Plain; constraints Plain; test NormDispIncr 1e-14 20; algorithm Newton
  integrator LoadControl 1.0; analysis Static
  analyze 1
  return [nodeDisp 3 1]
}

foreach {name option} {default {} -noeas -noeas} {
  set alone [run 0 {*}$option]
  set beside [run 1 {*}$option]
  puts [format "%-8s node 3, x displacement: alone %.6e, beside an unconnected element %.6e" $name $alone $beside]
  if {abs($beside - $alone) > 1e-9 * abs($alone)} {
    puts [format "WRONG: %s, %.1f %% apart" $name [expr {100.0 * abs($beside / $alone - 1.0)}]]
  } else { puts "correct" }
}
