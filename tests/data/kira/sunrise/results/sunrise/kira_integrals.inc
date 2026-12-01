id sunrise(0,1,2,0,0) =
 + sunrise(0,1,1,0,0)*(num((d-2))*den(2*msq))
;

id sunrise(0,2,1,0,0) =
 + sunrise(0,1,1,0,0)*(num((d-2))*den(2*msq))
;

id sunrise(1,1,2,0,0) =
 + sunrise(2,1,1,0,0)*(1)
;

id sunrise(1,2,1,0,0) =
 + sunrise(2,1,1,0,0)*(1)
;

id sunrise(2,0,1,0,0) =
 + sunrise(0,1,1,0,0)*(num((d-2))*den(2*msq))
;

id sunrise(2,1,0,0,0) =
 + sunrise(0,1,1,0,0)*(num((d-2))*den(2*msq))
;

id sunrise(2,1,1,-1,0) =
 + sunrise(2,1,1,0,0)*(2*s-2*msq)
 + sunrise(1,1,1,0,0)*(d-3)
 + sunrise(0,1,1,0,0)*(num((d-2))*den(2*msq))
;

id sunrise(2,1,1,0,-1) =
 + sunrise(2,1,1,0,0)*(2*s-2*msq)
 + sunrise(1,1,1,0,0)*(d-3)
 + sunrise(0,1,1,0,0)*(num((d-2))*den(2*msq))
;

id sunrise(2,1,2,0,0) =
 + sunrise(2,1,1,0,0)*(num(((-2*d+6)*s+(-6*d+18)*msq))*den(s^2+(-10*msq)*s+9*msq^2))
 + sunrise(1,1,1,0,0)*(num((3*d^2-17*d+24))*den(s^2+(-10*msq)*s+9*msq^2))
 + sunrise(0,1,1,0,0)*(num(((d^2-4*d+4)*s+(-3*d^2+12*d-12)*msq))*den((4*msq^2)*s^2+(-40*msq^3)*s+36*msq^4))
;

id sunrise(2,2,1,0,0) =
 + sunrise(2,1,1,0,0)*(num(((-2*d+6)*s+(-6*d+18)*msq))*den(s^2+(-10*msq)*s+9*msq^2))
 + sunrise(1,1,1,0,0)*(num((3*d^2-17*d+24))*den(s^2+(-10*msq)*s+9*msq^2))
 + sunrise(0,1,1,0,0)*(num(((d^2-4*d+4)*s+(-3*d^2+12*d-12)*msq))*den((4*msq^2)*s^2+(-40*msq^3)*s+36*msq^4))
;

id sunrise(3,0,1,0,0) =
 + sunrise(0,1,1,0,0)*(num((d^2-6*d+8))*den(8*msq^2))
;

id sunrise(3,1,0,0,0) =
 + sunrise(0,1,1,0,0)*(num((d^2-6*d+8))*den(8*msq^2))
;

id sunrise(3,1,1,-1,0) =
 + sunrise(2,1,1,0,0)*(num(((d-4)*s^3+((-21*d+72)*msq)*s^2+((63*d-188)*msq^2)*s+(21*d-72)*msq^3))*den((2*msq)*s^2+(-20*msq^2)*s+18*msq^3))
 + sunrise(1,1,1,0,0)*(num(((3*d^2-17*d+24)*s^2+((-21*d^2+119*d-168)*msq)*s+(-6*d^2+34*d-48)*msq^2))*den((2*msq)*s^2+(-20*msq^2)*s+18*msq^3))
 + sunrise(0,1,1,0,0)*(num(((d^2-6*d+8)*s^2+((20*d-40)*msq)*s+(15*d^2-78*d+96)*msq^2))*den((8*msq^2)*s^2+(-80*msq^3)*s+72*msq^4))
;

id sunrise(3,1,1,0,-1) =
 + sunrise(2,1,1,0,0)*(num(((d-4)*s^3+((-21*d+72)*msq)*s^2+((63*d-188)*msq^2)*s+(21*d-72)*msq^3))*den((2*msq)*s^2+(-20*msq^2)*s+18*msq^3))
 + sunrise(1,1,1,0,0)*(num(((3*d^2-17*d+24)*s^2+((-21*d^2+119*d-168)*msq)*s+(-6*d^2+34*d-48)*msq^2))*den((2*msq)*s^2+(-20*msq^2)*s+18*msq^3))
 + sunrise(0,1,1,0,0)*(num(((d^2-6*d+8)*s^2+((20*d-40)*msq)*s+(15*d^2-78*d+96)*msq^2))*den((8*msq^2)*s^2+(-80*msq^3)*s+72*msq^4))
;

id sunrise(3,1,1,0,0) =
 + sunrise(2,1,1,0,0)*(num(((d-4)*s^2+((-22*d+76)*msq)*s+(69*d-216)*msq^2))*den((4*msq)*s^2+(-40*msq^2)*s+36*msq^3))
 + sunrise(1,1,1,0,0)*(num(((3*d^2-17*d+24)*s+(-21*d^2+119*d-168)*msq))*den((4*msq)*s^2+(-40*msq^2)*s+36*msq^3))
 + sunrise(0,1,1,0,0)*(num((3*d^2-12*d+12))*den((4*msq)*s^2+(-40*msq^2)*s+36*msq^3))
;
