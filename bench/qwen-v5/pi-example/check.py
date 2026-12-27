from validator import validate
assert validate("id,qty\na,2")
assert not validate("id,qty\na,-1")
assert not validate("id,qty\na,1\na,1")
assert not validate("id,qty\n")
print("PASS")
assert validate('id,qty\n"a,b",2')
assert not validate('id,qty\n"a,b",2\n"a,b",3')
