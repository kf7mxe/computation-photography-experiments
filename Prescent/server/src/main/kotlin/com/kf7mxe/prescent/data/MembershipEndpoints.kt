package com.kf7mxe.prescent.data

import com.lightningkite.lightningserver.auth.id
import com.lightningkite.lightningserver.auth.require
import com.lightningkite.lightningserver.definition.builder.ServerBuilder
import com.lightningkite.lightningserver.typed.ModelRestEndpoints
import com.lightningkite.lightningserver.typed.auth
import com.lightningkite.lightningserver.typed.modelInfo
import com.kf7mxe.prescent.*
import com.kf7mxe.prescent.UserAuth.MembershipsCache.memberships
import com.kf7mxe.prescent.UserAuth.RoleCache.userRole
import com.lightningkite.services.database.*

object MembershipEndpoints : ServerBuilder() {

    val info = Server.database.modelInfo(
        auth = UserAuth.require(),
        tableName = "Membership",
        permissions = {
            val isSystemAdmin = auth.userRole() >= UserRole.Admin
            val myMemberships = auth.memberships()
            val myOrgIds = myMemberships.map { it.organization }.toSet()
            val adminOrgIds = myMemberships.filter { it.role >= MemberRole.Admin }.map { it.organization }.toSet()

            val ownerOrgIds = myMemberships.filter { it.role >= MemberRole.Owner }.map { it.organization }.toSet()

            val systemAdmin = Condition(isSystemAdmin)
            val inMyOrg = condition<Membership> { it.organization inside myOrgIds }
            val inOwnerOrg = condition<Membership> { it.organization inside ownerOrgIds }
            // Claude: org admins manage everyone below Owner; only owners (or system admins) touch Owner memberships.
            val canManage = systemAdmin or inOwnerOrg or condition<Membership> {
                (it.organization inside adminOrgIds) and (it.role inside setOf(MemberRole.NoOne, MemberRole.Member, MemberRole.Admin))
            }

            ModelPermissions(
                create = canManage,
                read = systemAdmin or inMyOrg,
                update = canManage,
                updateRestrictions = updateRestrictions {
                    it.organization.cannotBeModified()
                    it.user.cannotBeModified()
                    it.createdAt.cannotBeModified()
                    it.role.requires(systemAdmin or inOwnerOrg)
                    it.deactivatedAt.requires(canManage)
                },
                delete = canManage,
            )
        }
    )

    val rest = path include ModelRestEndpoints(info)
}
